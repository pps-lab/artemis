//! Prover and verifier of the Artemis CP-SNARK (`poly`, `poly_merged`, `pedersen`): a halo2 proof plus
//! the CP-link that ties the external weight commitments c_1, ..., c_l to the weights inside the circuit
//! (paper, Figure 5, compiled with Fiat-Shamir).
//!
//! The circuit reveals rho = mu(beta) + sum_t alpha^t w_t(beta) (`gadgets/poly_5.rs`), and the prover opens
//! c = c_mu + sum_t alpha^t c_t to rho at beta. `pedersen` is the unmasked variant with one commitment:
//! rho = w_1(beta), and c_1 itself is opened.
//!
//! Zero knowledge (the Horner schemes, IPA and KZG): the external commitments are hiding, c = Com(w; r) with a
//! uniform blind r: IPA's c = sum_i w_i G_i + r W, and for KZG params with the hiding generator pair
//! (`HidingKZG`, set by the benchmark for every KZG scheme) c = [w(tau)]G1 + r h with h = [gamma]G1 from the
//! setup; with plain KZG params `commit` ignores the blind (the tests' zero-knowledge control). The mask mu is
//! fresh and uniform for every proof. c_t and c_mu are then uniform, and so is
//! rho = mu + sum_t alpha^t w_t(beta). The openings are zero knowledge too: IPA's by construction, and with
//! hiding KZG params the multi-open (SHPLONK, GWC) blinds its commitments with h and sends one more element.
//! halo2's own commitments are hiding in the same way, besides its blinding rows. `pedersen`'s commitment is
//! hiding too, but it reveals rho = w(beta) itself (no mask).
//!
//! Transcript order, identical on both sides (one transcript for the whole proof):
//!
//!   1. the external weight commitments c_1, ..., c_l (statement, absorbed but not sent),
//!   2. c_mu, the commitment to the mask (sent),
//!   3. the halo2 proof: vk, instance, first-phase advice commitments (they contain the weights and mu),
//!      squeeze the phase challenges beta and alpha, accumulator commitment, ..., the evaluations of the
//!      extra openings, the multi-open argument,
//!   4. with IPA, or with KZG when the weight polynomials are larger than the circuit params: a standalone
//!      opening of c at beta, which continues on the same transcript.
//!
//! Hence alpha and beta depend on all commitments (a prover cannot pick one after seeing them), and the
//! standalone opening is bound to the commitments, alpha, beta, rho and the main proof.
//!
//! The benchmark (`proving_ipa.rs`, `proving_kzg.rs`) and the tests (`tests/artemis_link.rs`) both go
//! through [`prove`] and [`verify`].
use std::fmt::Debug;
use std::marker::PhantomData;

use ff::{Field, FromUniformBytes, PrimeField, WithSmallOrderMulGroup};
use group::Curve;
use halo2_proofs::{
  helpers::SerdeCurveAffine,
  plonk::{
    combine_external_terms, create_proof, verify_proof, Circuit, Error, ExternalTerm, ExtraPoint, ExtraProverQuery, ExtraVerifierQuery, ProvingKey,
    VerifyingKey,
  },
  poly::{
    commitment::{Blind, Params, ParamsProver, Prover, Verifier, MSM},
    ipa::{
      commitment::{self as ipa_opening, IPACommitmentScheme, ParamsIPA},
      multiopen::{ProverIPA, VerifierIPA},
      strategy::SingleStrategy as SingleStrategyIPA,
    },
    kzg::{
      commitment::{KZGCommitmentScheme, ParamsKZG},
      multiopen::{ProverGWC, ProverSHPLONK, VerifierGWC, VerifierSHPLONK},
      strategy::SingleStrategy as SingleStrategyKZG,
    },
    Coeff, LagrangeCoeff, Polynomial, ProverQuery, VerificationStrategy, VerifierQuery,
  },
  transcript::{Blake2bRead, Blake2bWrite, Challenge255, Transcript, TranscriptRead, TranscriptReadBuffer, TranscriptWrite, TranscriptWriterBuffer},
};
use halo2curves::{
  pairing::{Engine, MultiMillerLoop},
  pasta::EqAffine,
  CurveAffine,
};
use rand_core::RngCore;

/// Index of the evaluation point beta among the circuit's phase challenges.
pub const BETA: usize = 0;
/// Index of the combination challenge alpha (masked schemes only).
pub const ALPHA: usize = 1;

pub type WriteTranscript<C> = Blake2bWrite<Vec<u8>, C, Challenge255<C>>;
pub type ReadTranscript<'a, C> = Blake2bRead<&'a [u8], C, Challenge255<C>>;

type Scalar<PC> = <<PC as LinkPC>::Curve as CurveAffine>::ScalarExt;

/// What halo2's prover hands back besides the proof.
#[derive(Clone, Debug)]
pub struct ProverOutput<F> {
  pub advice_lagrange: Vec<Polynomial<F, LagrangeCoeff>>,
  pub advice_blind: Vec<F>,
  /// Phase challenges, indexed as in the constraint system.
  pub challenges: Vec<F>,
}

/// What halo2's verifier hands back besides the verdict.
#[derive(Clone, Debug)]
pub struct VerifierOutput<F> {
  /// Claimed evaluations of the extra queries, in their order.
  pub extra_evals: Vec<F>,
  /// Phase challenges, indexed as in the constraint system.
  pub challenges: Vec<F>,
}

/// A halo2 polynomial commitment backend: the circuit proof and single openings on a given transcript.
pub trait LinkPC {
  type Curve: CurveAffine<ScalarExt: PrimeField + Ord + FromUniformBytes<64> + WithSmallOrderMulGroup<3>>;
  type Params;

  /// Whether the weight opening is folded into the circuit proof's multi-open argument when the weight
  /// polynomials fit the circuit params (KZG); otherwise it is a standalone opening (IPA).
  const FOLD_WEIGHT_OPENING: bool;

  fn params_n(params: &Self::Params) -> usize;

  /// Commitment to `poly` with `blind`: IPA always uses the blind, KZG with hiding params
  /// (`[p(tau)]G1 + blind h`, see `HidingKZG`); plain KZG ignores it.
  fn commit(params: &Self::Params, poly: &Polynomial<Scalar<Self>, Coeff>, blind: Blind<Scalar<Self>>) -> Self::Curve;

  /// The circuit proof, appended to `transcript`.
  fn create_circuit_proof<Cir: Circuit<Scalar<Self>>, R: RngCore>(
    params: &Self::Params,
    pk: &ProvingKey<Self::Curve>,
    circuit: &Cir,
    instances: &[&[Scalar<Self>]],
    rng: R,
    transcript: &mut WriteTranscript<Self::Curve>,
    extra_queries: &[ExtraProverQuery<'_, Scalar<Self>>],
  ) -> Result<ProverOutput<Scalar<Self>>, Error>;

  /// Verifies the circuit proof read from `transcript`, including the final MSM / pairing check.
  fn verify_circuit_proof(
    params: &Self::Params,
    vk: &VerifyingKey<Self::Curve>,
    instances: &[&[Scalar<Self>]],
    transcript: &mut ReadTranscript<'_, Self::Curve>,
    extra_queries: &[ExtraVerifierQuery<'_, Self::Curve>],
  ) -> Result<VerifierOutput<Scalar<Self>>, Error>;

  /// Opens a polynomial at a point, appended to `transcript`.
  fn open<R: RngCore>(
    params: &Self::Params,
    rng: R,
    transcript: &mut WriteTranscript<Self::Curve>,
    query: ProverQuery<'_, Self::Curve>,
  ) -> Result<(), Error>;

  /// Verifies the opening of `sum_i combiner^i * commitments[i]` to `eval` at `point`, read from
  /// `transcript`, including the final check.
  fn verify_opening(
    params: &Self::Params,
    transcript: &mut ReadTranscript<'_, Self::Curve>,
    commitments: &[Self::Curve],
    combiner: Scalar<Self>,
    point: Scalar<Self>,
    eval: Scalar<Self>,
  ) -> Result<(), Error>;
}

/// IPA over the Pasta curves.
pub struct IpaLink;

/// KZG: SHPLONK for the circuit proof, GWC for the standalone opening.
pub struct KzgLink<E>(PhantomData<E>);

impl LinkPC for IpaLink {
  type Curve = EqAffine;
  type Params = ParamsIPA<EqAffine>;

  const FOLD_WEIGHT_OPENING: bool = false;

  fn params_n(params: &Self::Params) -> usize {
    params.n() as usize
  }

  fn commit(params: &Self::Params, poly: &Polynomial<Scalar<Self>, Coeff>, blind: Blind<Scalar<Self>>) -> EqAffine {
    params.commit(poly, blind).to_affine()
  }

  fn create_circuit_proof<Cir: Circuit<Scalar<Self>>, R: RngCore>(
    params: &Self::Params,
    pk: &ProvingKey<EqAffine>,
    circuit: &Cir,
    instances: &[&[Scalar<Self>]],
    rng: R,
    transcript: &mut WriteTranscript<EqAffine>,
    extra_queries: &[ExtraProverQuery<'_, Scalar<Self>>],
  ) -> Result<ProverOutput<Scalar<Self>>, Error> {
    let mut out = ProverOutput { advice_lagrange: vec![], advice_blind: vec![], challenges: vec![] };
    create_proof::<IPACommitmentScheme<EqAffine>, ProverIPA<EqAffine>, _, _, _, _>(
      params,
      pk,
      std::slice::from_ref(circuit),
      &[instances],
      rng,
      transcript,
      &mut out.advice_lagrange,
      &mut out.advice_blind,
      extra_queries,
      &mut out.challenges,
    )?;
    Ok(out)
  }

  fn verify_circuit_proof(
    params: &Self::Params,
    vk: &VerifyingKey<EqAffine>,
    instances: &[&[Scalar<Self>]],
    transcript: &mut ReadTranscript<'_, EqAffine>,
    extra_queries: &[ExtraVerifierQuery<'_, EqAffine>],
  ) -> Result<VerifierOutput<Scalar<Self>>, Error> {
    let mut out = VerifierOutput { extra_evals: vec![], challenges: vec![] };
    verify_proof::<IPACommitmentScheme<EqAffine>, VerifierIPA<EqAffine>, _, _, _>(
      params,
      vk,
      SingleStrategyIPA::new(params),
      &[instances],
      transcript,
      extra_queries,
      &mut out.extra_evals,
      &mut out.challenges,
    )?;
    Ok(out)
  }

  fn open<R: RngCore>(
    params: &Self::Params,
    rng: R,
    transcript: &mut WriteTranscript<EqAffine>,
    query: ProverQuery<'_, EqAffine>,
  ) -> Result<(), Error> {
    ipa_opening::create_proof(params, rng, transcript, query.poly, query.blind, query.point).map_err(Error::from)
  }

  fn verify_opening(
    params: &Self::Params,
    transcript: &mut ReadTranscript<'_, EqAffine>,
    commitments: &[EqAffine],
    combiner: Scalar<Self>,
    point: Scalar<Self>,
    eval: Scalar<Self>,
  ) -> Result<(), Error> {
    let combined = combine_commitments(params.empty_msm(), commitments, combiner);
    let guard = ipa_opening::verify_proof(params, combined, transcript, point, eval).map_err(|_| Error::Opening)?;
    if guard.use_challenges().check() {
      Ok(())
    } else {
      Err(Error::Opening)
    }
  }
}

impl<
    E: Engine<
        G1Affine: SerdeCurveAffine,
        G2Affine: SerdeCurveAffine,
        Scalar: FromUniformBytes<64> + Ord + WithSmallOrderMulGroup<3>,
      > + Debug
      + MultiMillerLoop,
  > LinkPC for KzgLink<E>
{
  type Curve = E::G1Affine;
  type Params = ParamsKZG<E>;

  const FOLD_WEIGHT_OPENING: bool = true;

  fn params_n(params: &Self::Params) -> usize {
    params.n() as usize
  }

  fn commit(params: &Self::Params, poly: &Polynomial<E::Scalar, Coeff>, blind: Blind<E::Scalar>) -> E::G1Affine {
    params.commit(poly, blind).to_affine()
  }

  fn create_circuit_proof<Cir: Circuit<E::Scalar>, R: RngCore>(
    params: &Self::Params,
    pk: &ProvingKey<E::G1Affine>,
    circuit: &Cir,
    instances: &[&[E::Scalar]],
    rng: R,
    transcript: &mut WriteTranscript<E::G1Affine>,
    extra_queries: &[ExtraProverQuery<'_, E::Scalar>],
  ) -> Result<ProverOutput<E::Scalar>, Error> {
    let mut out = ProverOutput { advice_lagrange: vec![], advice_blind: vec![], challenges: vec![] };
    create_proof::<KZGCommitmentScheme<E>, ProverSHPLONK<'_, E>, _, _, _, _>(
      params,
      pk,
      std::slice::from_ref(circuit),
      &[instances],
      rng,
      transcript,
      &mut out.advice_lagrange,
      &mut out.advice_blind,
      extra_queries,
      &mut out.challenges,
    )?;
    Ok(out)
  }

  fn verify_circuit_proof(
    params: &Self::Params,
    vk: &VerifyingKey<E::G1Affine>,
    instances: &[&[E::Scalar]],
    transcript: &mut ReadTranscript<'_, E::G1Affine>,
    extra_queries: &[ExtraVerifierQuery<'_, E::G1Affine>],
  ) -> Result<VerifierOutput<E::Scalar>, Error> {
    let mut out = VerifierOutput { extra_evals: vec![], challenges: vec![] };
    verify_proof::<KZGCommitmentScheme<E>, VerifierSHPLONK<'_, E>, _, _, SingleStrategyKZG<'_, E>>(
      params,
      vk,
      SingleStrategyKZG::new(params),
      &[instances],
      transcript,
      extra_queries,
      &mut out.extra_evals,
      &mut out.challenges,
    )?;
    Ok(out)
  }

  fn open<R: RngCore>(
    params: &Self::Params,
    rng: R,
    transcript: &mut WriteTranscript<E::G1Affine>,
    query: ProverQuery<'_, E::G1Affine>,
  ) -> Result<(), Error> {
    ProverGWC::new(params).create_proof(rng, transcript, [query]).map_err(Error::from)
  }

  fn verify_opening(
    params: &Self::Params,
    transcript: &mut ReadTranscript<'_, E::G1Affine>,
    commitments: &[E::G1Affine],
    combiner: E::Scalar,
    point: E::Scalar,
    eval: E::Scalar,
  ) -> Result<(), Error> {
    let combined = combine_commitments(params.empty_msm(), commitments, combiner);
    let queries = [VerifierQuery::new_msm(&combined, point, eval)];
    let verifier = VerifierGWC::new(params);
    <SingleStrategyKZG<'_, E> as VerificationStrategy<'_, KZGCommitmentScheme<E>, VerifierGWC<'_, E>>>::process(
      SingleStrategyKZG::new(params),
      |msm| verifier.verify_proof(transcript, queries, msm).map_err(|_| Error::Opening),
    )
  }
}

/// `msm + sum_i combiner^i * commitments[i]`.
fn combine_commitments<C: CurveAffine, M: MSM<C>>(mut msm: M, commitments: &[C], combiner: C::ScalarExt) -> M {
  let mut power = C::ScalarExt::ONE;
  for commitment in commitments {
    msm.append_term(power, (*commitment).into());
    power *= combiner;
  }
  msm
}

/// The public shape of the link, known to prover and verifier.
#[derive(Clone, Copy, Debug)]
pub struct LinkShape {
  /// Advice column of the accumulator; its row 0 holds rho.
  pub acc_column: usize,
  /// Number l of external weight commitments, fixed by the circuit.
  pub num_commitments: usize,
  /// Whether rho is masked (Figure 5; the Horner schemes). Unmasked: `pedersen`, one commitment.
  pub masked: bool,
}

/// The prover's openings of the external weight commitments, and the mask.
#[derive(Clone, Debug)]
pub struct LinkWitness<'a, F: Field> {
  /// w_1, ..., w_l (coefficients: the weights in the order of the circuit's Horner region).
  pub polys: &'a [Polynomial<F, Coeff>],
  /// The blinds r_1, ..., r_l of their commitments.
  pub blinds: &'a [Blind<F>],
  /// The mask mu as a constant polynomial: the value of the circuit's mask cell, fresh and uniform for every
  /// proof. `None` for the unmasked variant.
  pub mask: Option<&'a Polynomial<F, Coeff>>,
}

/// Why a CP-SNARK proof was rejected.
#[derive(Debug)]
pub enum LinkError {
  /// The number of commitments differs from the circuit's.
  Statement,
  /// The halo2 proof (including the openings folded into its multi-open argument) does not verify.
  Circuit(Error),
  /// The accumulator cell opened by the circuit proof differs from the combined commitment's opening at beta.
  Evaluation,
  /// The standalone opening of the combined commitment does not verify.
  WeightOpening(Error),
}

/// Absorbs the external commitments. Must be the first thing that happens to the transcript, on both
/// sides: every challenge of the proof then depends on them.
fn absorb_commitments<C: CurveAffine, T: Transcript<C, Challenge255<C>>>(transcript: &mut T, commitments: &[C]) -> Result<(), Error>
where
  C::Scalar: FromUniformBytes<64>,
{
  for commitment in commitments {
    transcript.common_point(*commitment)?;
  }
  Ok(())
}

fn check_challenges<C: CurveAffine<ScalarExt: FromUniformBytes<64>>>(vk: &VerifyingKey<C>, shape: LinkShape) -> usize {
  let num_challenges = if shape.masked { 2 } else { 1 };
  assert_eq!(vk.cs().num_challenges(), num_challenges, "expected beta (and alpha, if masked) to be the only challenges");
  // The unmasked variant has a single term, which any combiner leaves alone.
  if shape.masked { ALPHA } else { BETA }
}

/// Artemis prover. `weight_params` are the params of the weight commitments when they are larger than the
/// circuit's (the weight opening is then standalone); `None`: the commitments were made with `params`, and the
/// weight opening is folded into halo2's multi-open argument if `PC::FOLD_WEIGHT_OPENING` (KZG), else
/// standalone with `params` (IPA).
pub fn prove<PC: LinkPC, Cir: Circuit<Scalar<PC>>, R: RngCore>(
  params: &PC::Params,
  weight_params: Option<&PC::Params>,
  pk: &ProvingKey<PC::Curve>,
  circuit: &Cir,
  instances: &[&[Scalar<PC>]],
  shape: LinkShape,
  commitments: &[PC::Curve],
  witness: &LinkWitness<'_, Scalar<PC>>,
  mut rng: R,
) -> Result<(Vec<u8>, ProverOutput<Scalar<PC>>), Error> {
  assert_eq!(commitments.len(), shape.num_commitments);
  assert_eq!(witness.polys.len(), shape.num_commitments);
  assert_eq!(witness.blinds.len(), shape.num_commitments);
  assert_eq!(witness.mask.is_some(), shape.masked);
  assert!(shape.masked || shape.num_commitments == 1);
  let combiner = check_challenges(pk.get_vk(), shape);
  let link_params = weight_params.unwrap_or(params);
  let fold = weight_params.is_none() && PC::FOLD_WEIGHT_OPENING;
  let mut transcript = WriteTranscript::<PC::Curve>::init(vec![]);
  absorb_commitments(&mut transcript, commitments)?;

  // The terms of w* = mu + sum_t alpha^t w_t with their blinds.
  let mut terms: Vec<ExternalTerm<'_, Scalar<PC>>> = vec![];
  if let Some(mask) = witness.mask {
    let blind = Blind(Scalar::<PC>::random(&mut rng));
    transcript.write_point(PC::commit(link_params, mask, blind))?;
    terms.push(ExternalTerm { poly: mask, blind });
  }
  terms.extend(witness.polys.iter().zip(witness.blinds).map(|(poly, blind)| ExternalTerm { poly, blind: *blind }));

  let mut queries = vec![ExtraProverQuery::Advice { column: shape.acc_column, point: ExtraPoint::Fixed(Scalar::<PC>::ONE) }];
  if fold {
    queries.push(ExtraProverQuery::External { terms: &terms, combiner, point: ExtraPoint::Challenge(BETA) });
  }
  let out = PC::create_circuit_proof(params, pk, circuit, instances, &mut rng, &mut transcript, &queries)?;

  if !fold {
    let (poly, blind) = combine_external_terms(&terms, out.challenges[combiner], PC::params_n(link_params));
    let query = ProverQuery { point: out.challenges[BETA], poly: &poly, blind };
    PC::open(link_params, &mut rng, &mut transcript, query)?;
  }
  Ok((transcript.finalize(), out))
}

/// Artemis verifier; the arguments mirror [`prove`]. alpha, beta and rho are taken from the transcript,
/// never from the prover.
pub fn verify<PC: LinkPC>(
  params: &PC::Params,
  weight_params: Option<&PC::Params>,
  vk: &VerifyingKey<PC::Curve>,
  instances: &[&[Scalar<PC>]],
  shape: LinkShape,
  commitments: &[PC::Curve],
  proof: &[u8],
) -> Result<(), LinkError> {
  if commitments.len() != shape.num_commitments {
    return Err(LinkError::Statement);
  }
  let combiner = check_challenges(vk, shape);
  let link_params = weight_params.unwrap_or(params);
  let fold = weight_params.is_none() && PC::FOLD_WEIGHT_OPENING;
  let mut transcript = ReadTranscript::<PC::Curve>::init(proof);
  absorb_commitments(&mut transcript, commitments).map_err(LinkError::Circuit)?;

  // The terms of c = c_mu + sum_t alpha^t c_t.
  let mut terms = vec![];
  if shape.masked {
    terms.push(transcript.read_point().map_err(|e| LinkError::Circuit(e.into()))?);
  }
  terms.extend_from_slice(commitments);

  let mut queries = vec![ExtraVerifierQuery::Advice { column: shape.acc_column, point: ExtraPoint::Fixed(Scalar::<PC>::ONE) }];
  if fold {
    queries.push(ExtraVerifierQuery::External { commitments: &terms, combiner, point: ExtraPoint::Challenge(BETA) });
  }
  let out = PC::verify_circuit_proof(params, vk, instances, &mut transcript, &queries).map_err(LinkError::Circuit)?;

  // CP-link check: the opened accumulator cell equals the combined commitment's opening at beta.
  let rho = out.extra_evals[0];
  if fold {
    if rho != out.extra_evals[1] {
      return Err(LinkError::Evaluation);
    }
    Ok(())
  } else {
    PC::verify_opening(link_params, &mut transcript, &terms, out.challenges[combiner], out.challenges[BETA], rho)
      .map_err(LinkError::WeightOpening)
  }
}

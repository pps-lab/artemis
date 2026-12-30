//! End-to-end tests of the Artemis CP-SNARK on a tiny circuit: the real masked Horner gadget (`Poly5Chip`),
//! the real prover and verifier (`utils::artemis_link`), IPA and KZG, with weight polynomials that fit the
//! circuit params (`k_weights <= k`; KZG folds the weight opening into halo2's multi-open argument, IPA opens
//! them standalone) and larger ones (`k_weights > k`, standalone), for l = 1 and l = 3 external commitments.
//! The commitments are hiding (KZG: params with the hiding generator pair, so every
//! commitment is [p(tau)]G1 + r h and every opening hiding), and the mask is fresh for every proof (zero
//! knowledge).
//!
//!   cargo test --release --test artemis_link
use std::rc::Rc;

use ff::{Field, PrimeField};
use halo2_proofs::{
  circuit::{Layouter, SimpleFloorPlanner, Value},
  plonk::{
    combine_external_terms, keygen_pk, keygen_vk, Circuit, Column, ConstraintSystem, Error, ExternalTerm, ExtraPoint, ExtraProverQuery,
    ExtraVerifierQuery, FirstPhase, Fixed, ProvingKey, SecondPhase,
  },
  poly::{
    commitment::{Blind, ParamsProver},
    ipa::commitment::ParamsIPA,
    kzg::commitment::{HidingKZG, ParamsKZG},
    Coeff, Polynomial, ProverQuery,
  },
  transcript::{TranscriptRead, TranscriptReadBuffer, TranscriptWrite, TranscriptWriterBuffer},
};
use halo2curves::{bn256::Bn256, CurveAffine};
use rand::{rngs::StdRng, SeedableRng};
use zkml::{
  gadgets::{gadget::GadgetConfig, poly_5::Poly5Chip},
  utils::artemis_link::{self, IpaLink, KzgLink, LinkError, LinkPC, LinkShape, LinkWitness, ReadTranscript, WriteTranscript, ALPHA, BETA},
};

type Kzg = KzgLink<Bn256>;
type F<PC> = <<PC as LinkPC>::Curve as CurveAffine>::ScalarExt;
type Poly<Fr> = Polynomial<Fr, Coeff>;

/// The mask and the weights of each commitment where the Horner gate reads them, and the accumulator.
/// `acc_weights` / `acc_mask` (default: the cells) feed the accumulator, so a test can make the
/// accumulator disagree with the cells: then only the gates stand between the prover and a false proof.
#[derive(Clone, Debug)]
struct TinyCircuit<Fr> {
  weights: Vec<Vec<Fr>>,
  mask: Fr,
  acc_weights: Option<Vec<Vec<Fr>>>,
  acc_mask: Option<Fr>,
}

#[derive(Clone, Debug, Default)]
struct TinyParams {
  num_commitments: usize,
}

#[derive(Clone, Debug)]
struct TinyConfig {
  gadget: Rc<GadgetConfig>,
  constants: Column<Fixed>,
}

/// Weight columns per commitment (m).
const COLS: usize = 3;

impl<Fr: PrimeField> Circuit<Fr> for TinyCircuit<Fr> {
  type Config = TinyConfig;
  type FloorPlanner = SimpleFloorPlanner;
  type Params = TinyParams;

  fn params(&self) -> TinyParams {
    TinyParams { num_commitments: self.weights.len() }
  }

  fn without_witnesses(&self) -> Self {
    self.clone()
  }

  fn configure(_: &mut ConstraintSystem<Fr>) -> TinyConfig {
    unreachable!("configure_with_params is used")
  }

  fn configure_with_params(meta: &mut ConstraintSystem<Fr>, params: TinyParams) -> TinyConfig {
    // The degree of the model circuits; the fork's quotient evaluator does not support degree 3.
    meta.set_minimum_degree(5);
    let mut gadget = GadgetConfig { poly_commit: true, use_selectors: true, poly_ell: COLS, poly_commitments: params.num_commitments, ..Default::default() };
    gadget.columns_poly = (0..COLS * params.num_commitments).map(|_| meta.advice_column_in(FirstPhase)).collect();
    gadget.beta = meta.challenge_usable_after(FirstPhase);
    gadget.alpha = meta.challenge_usable_after(FirstPhase);
    assert_eq!((gadget.beta.index(), gadget.alpha.index()), (BETA, ALPHA));
    gadget.columns_poly.push(meta.advice_column_in(SecondPhase));
    let gadget = Poly5Chip::<Fr>::configure(meta, gadget);
    for col in gadget.columns_poly.iter() {
      meta.enable_equality(*col);
    }
    let constants = meta.fixed_column();
    meta.enable_equality(constants);
    TinyConfig { gadget: Rc::new(gadget), constants }
  }

  fn synthesize(&self, config: TinyConfig, mut layouter: impl Layouter<Fr>) -> Result<(), Error> {
    let zero = layouter.assign_region(|| "zero", |mut region| region.assign_fixed(|| "zero", config.constants, 0, || Value::known(Fr::ZERO)))?;
    let alpha = layouter.get_challenge(config.gadget.alpha);
    let beta = layouter.get_challenge(config.gadget.beta);
    let cells = Poly5Chip::construct(config.gadget.clone(), alpha, beta, self.weights.clone(), self.mask);
    let acc_weights = self.acc_weights.clone().unwrap_or(self.weights.clone());
    let acc = Poly5Chip::construct(config.gadget.clone(), alpha, beta, acc_weights, self.acc_mask.unwrap_or(self.mask));
    layouter.assign_region(|| "Artemis weights", |mut region| cells.assign_weights(&mut region, &zero).map(|_| ()))?;
    acc.assign(layouter.namespace(|| "horner"), &zero)?;
    Ok(())
  }
}

trait TestPC: LinkPC {
  /// `hiding`: KZG params with the hiding generator pair (no effect on IPA, whose commitments always hide).
  fn setup(k: u32, hiding: bool) -> Self::Params;
  fn keygen(params: &Self::Params, circuit: &TinyCircuit<F<Self>>) -> ProvingKey<Self::Curve>;
}

impl TestPC for IpaLink {
  fn setup(k: u32, _hiding: bool) -> Self::Params {
    ParamsIPA::new(k)
  }
  fn keygen(params: &Self::Params, circuit: &TinyCircuit<F<Self>>) -> ProvingKey<Self::Curve> {
    keygen_pk(params, keygen_vk(params, circuit).unwrap(), circuit).unwrap()
  }
}

impl TestPC for Kzg {
  fn setup(k: u32, hiding: bool) -> Self::Params {
    // One hiding generator pair for all sizes: gamma is independent of tau.
    let mut params = ParamsKZG::new(k);
    if hiding {
      params.set_hiding(HidingKZG::setup(StdRng::seed_from_u64(7)));
    }
    params
  }
  fn keygen(params: &Self::Params, circuit: &TinyCircuit<F<Self>>) -> ProvingKey<Self::Curve> {
    keygen_pk(params, keygen_vk(params, circuit).unwrap(), circuit).unwrap()
  }
}

/// An honest prover's state: circuit, weights, blinds, commitments and mask.
struct Setup<PC: TestPC> {
  params: PC::Params,
  weight_params: Option<PC::Params>,
  pk: ProvingKey<PC::Curve>,
  shape: LinkShape,
  circuit: TinyCircuit<F<PC>>,
  polys: Vec<Poly<F<PC>>>,
  blinds: Vec<Blind<F<PC>>>,
  coms: Vec<PC::Curve>,
  mask: Poly<F<PC>>,
}

impl<PC: TestPC> Setup<PC> {
  /// 2^6 rows. `folded`: every weight polynomial fits the circuit params (<= 64 coefficients; KZG folds the
  /// weight opening, IPA opens it standalone with the circuit params); otherwise the longest does not (120). With 3 commitments the first two have the same length (so they can be
  /// swapped without changing the circuit) and the third is shorter (so its last rows are padding).
  fn new(folded: bool, num_commitments: usize) -> Self {
    Self::new_with(folded, num_commitments, true)
  }

  /// `hiding = false`: plain KZG params, whose commitments ignore the blind (the masked protocol before the
  /// hiding commitments; the zero-knowledge control). No effect on IPA, whose commitments always hide.
  fn new_with(folded: bool, num_commitments: usize, hiding: bool) -> Self {
    let sizes: &[usize] = match (folded, num_commitments) {
      (true, 1) => &[59],
      (false, 1) => &[119],
      (true, 3) => &[60, 60, 44],
      (false, 3) => &[120, 120, 91],
      _ => unimplemented!(),
    };
    let mut rng = StdRng::seed_from_u64(1);
    let weights: Vec<Vec<F<PC>>> = sizes.iter().map(|n| (0..*n).map(|_| F::<PC>::random(&mut rng)).collect()).collect();
    let mask = F::<PC>::random(&mut rng);
    let circuit = TinyCircuit { weights: weights.clone(), mask, acc_weights: None, acc_mask: None };
    let params = PC::setup(6, hiding);
    let weight_params = if folded { None } else { Some(PC::setup(7, hiding)) };
    let pk = PC::keygen(&params, &circuit);
    let polys: Vec<Poly<F<PC>>> = weights.into_iter().map(Polynomial::from_coefficients_vec).collect();
    let blinds: Vec<_> = polys.iter().map(|_| Blind(F::<PC>::random(&mut rng))).collect();
    let link_params = weight_params.as_ref().unwrap_or(&params);
    let coms = polys.iter().zip(&blinds).map(|(poly, blind)| PC::commit(link_params, poly, *blind)).collect();
    let shape = LinkShape { acc_column: COLS * num_commitments, num_commitments, masked: true };
    Setup { params, weight_params, pk, shape, circuit, polys, blinds, coms, mask: Polynomial::from_coefficients_vec(vec![mask]) }
  }

  /// Whether the weight opening is folded into the circuit's multi-open (as `artemis_link::prove` decides).
  fn fold(&self) -> bool {
    self.weight_params.is_none() && PC::FOLD_WEIGHT_OPENING
  }

  /// The params of the weight commitments and of a standalone weight opening.
  fn link_params(&self) -> &PC::Params {
    self.weight_params.as_ref().unwrap_or(&self.params)
  }

  fn commit(&self, poly: &Poly<F<PC>>, blind: Blind<F<PC>>) -> PC::Curve {
    PC::commit(self.weight_params.as_ref().unwrap_or(&self.params), poly, blind)
  }

  /// Proves `circuit` against the statement `coms` with the opening `polys`/`blinds` and the mask `mask`.
  /// The seed fixes all prover randomness. Returns the proof and (alpha, beta).
  fn prove_with(
    &self,
    circuit: &TinyCircuit<F<PC>>,
    coms: &[PC::Curve],
    polys: &[Poly<F<PC>>],
    blinds: &[Blind<F<PC>>],
    mask: &Poly<F<PC>>,
    seed: u64,
  ) -> (Vec<u8>, F<PC>, F<PC>) {
    let witness = LinkWitness { polys, blinds, mask: Some(mask) };
    let rng = StdRng::seed_from_u64(seed);
    let (proof, out) =
      artemis_link::prove::<PC, _, _>(&self.params, self.weight_params.as_ref(), &self.pk, circuit, &[], self.shape, coms, &witness, rng).unwrap();
    (proof, out.challenges[ALPHA], out.challenges[BETA])
  }

  fn prove(&self, seed: u64) -> (Vec<u8>, F<PC>, F<PC>) {
    self.prove_with(&self.circuit, &self.coms, &self.polys, &self.blinds, &self.mask, seed)
  }

  fn verify(&self, coms: &[PC::Curve], proof: &[u8]) -> Result<(), LinkError> {
    artemis_link::verify::<PC>(&self.params, self.weight_params.as_ref(), self.pk.get_vk(), &[], self.shape, coms, proof)
  }

  /// The masked protocol without the transcript binding of the external commitments, and with the standalone
  /// opening on a fresh transcript (as on main at 3578e4e). Only used to show that the attack below is one.
  fn prove_unbound(&self, polys: &[Poly<F<PC>>], seed: u64) -> (Vec<u8>, Vec<u8>, F<PC>, F<PC>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let link_params = self.weight_params.as_ref().unwrap_or(&self.params);
    let mut transcript = WriteTranscript::<PC::Curve>::init(vec![]);
    let mask_blind = Blind(F::<PC>::random(&mut rng));
    transcript.write_point(PC::commit(link_params, &self.mask, mask_blind)).unwrap();
    let mut terms = vec![ExternalTerm { poly: &self.mask, blind: mask_blind }];
    terms.extend(polys.iter().zip(&self.blinds).map(|(poly, blind)| ExternalTerm { poly, blind: *blind }));
    let mut queries = vec![ExtraProverQuery::Advice { column: self.shape.acc_column, point: ExtraPoint::Fixed(F::<PC>::ONE) }];
    if self.fold() {
      queries.push(ExtraProverQuery::External { terms: &terms, combiner: ALPHA, point: ExtraPoint::Challenge(BETA) });
    }
    let out = PC::create_circuit_proof(&self.params, &self.pk, &self.circuit, &[], &mut rng, &mut transcript, &queries).unwrap();
    let mut opening = WriteTranscript::<PC::Curve>::init(vec![]);
    if !self.fold() {
      let weight_params = self.link_params();
      let (poly, blind) = combine_external_terms(&terms, out.challenges[ALPHA], PC::params_n(weight_params));
      PC::open(weight_params, &mut rng, &mut opening, ProverQuery { point: out.challenges[BETA], poly: &poly, blind }).unwrap();
    }
    (transcript.finalize(), opening.finalize(), out.challenges[ALPHA], out.challenges[BETA])
  }

  fn verifies_unbound(&self, coms: &[PC::Curve], proof: &[u8], opening: &[u8]) -> bool {
    let mut transcript = ReadTranscript::<PC::Curve>::init(proof);
    let mut terms = vec![transcript.read_point().unwrap()];
    terms.extend_from_slice(coms);
    let mut queries = vec![ExtraVerifierQuery::Advice { column: self.shape.acc_column, point: ExtraPoint::Fixed(F::<PC>::ONE) }];
    if self.fold() {
      queries.push(ExtraVerifierQuery::External { commitments: &terms, combiner: ALPHA, point: ExtraPoint::Challenge(BETA) });
    }
    let Ok(out) = PC::verify_circuit_proof(&self.params, self.pk.get_vk(), &[], &mut transcript, &queries) else { return false };
    if self.fold() {
      out.extra_evals[0] == out.extra_evals[1]
    } else {
      let mut opening = ReadTranscript::<PC::Curve>::init(opening);
      PC::verify_opening(self.link_params(), &mut opening, &terms, out.challenges[ALPHA], out.challenges[BETA], out.extra_evals[0]).is_ok()
    }
  }

  /// Asserts the error the CP-link check gives when the circuit's rho differs from the opening of c at beta.
  fn assert_link_mismatch(&self, res: Result<(), LinkError>) {
    match (self.fold(), res) {
      (true, Err(LinkError::Evaluation)) | (false, Err(LinkError::WeightOpening(_))) => {}
      (_, res) => panic!("expected the CP-link check to fail, got {:?}", res),
    }
  }

  /// Asserts the error a violated gate or copy constraint gives.
  fn assert_circuit_failure(&self, res: Result<(), LinkError>) {
    match res {
      Err(LinkError::Circuit(_)) => {}
      res => panic!("expected the circuit proof to fail, got {:?}", res),
    }
  }
}

/// f = w + (X - beta) * r for a random r: different weights with f(beta) = w(beta).
fn forge<Fr: PrimeField>(w: &Poly<Fr>, beta: Fr) -> Poly<Fr> {
  let mut rng = StdRng::seed_from_u64(99);
  let mut f = w.values.clone();
  for i in 0..f.len() - 1 {
    let r = Fr::random(&mut rng);
    f[i] -= beta * r;
    f[i + 1] += r;
  }
  let f = Polynomial::from_coefficients_vec(f);
  assert_eq!(f.evaluate(beta), w.evaluate(beta));
  assert_ne!(f.values, w.values);
  f
}

fn swap<T: Clone>(v: &[T], i: usize, j: usize) -> Vec<T> {
  let mut v = v.to_vec();
  v.swap(i, j);
  v
}

fn honest<PC: TestPC>(folded: bool, num_commitments: usize) {
  let s = Setup::<PC>::new(folded, num_commitments);
  let (proof, _, _) = s.prove(3);
  s.verify(&s.coms, &proof).unwrap();
  // A fresh mask gives a fresh proof for the same weights.
  let mut rng = StdRng::seed_from_u64(4);
  let mask = Polynomial::from_coefficients_vec(vec![F::<PC>::random(&mut rng)]);
  let circuit = TinyCircuit { mask: mask[0], ..s.circuit.clone() };
  let (proof_2, _, _) = s.prove_with(&circuit, &s.coms, &s.polys, &s.blinds, &mask, 3);
  s.verify(&s.coms, &proof_2).unwrap();
  // Every part of the proof matters: c_mu, the middle, the standalone opening at the end.
  for pos in [0, 10, proof.len() / 2, proof.len() - 40] {
    let mut bad = proof.clone();
    bad[pos] ^= 1;
    assert!(s.verify(&s.coms, &bad).is_err(), "flipped byte {} accepted", pos);
  }
  // The statement has exactly l commitments.
  assert!(matches!(s.verify(&s.coms[..num_commitments - 1], &proof), Err(LinkError::Statement)));
}

/// The attack of the unbound transcript: prove with weights w, read beta, then claim a commitment to
/// f = w + (X - beta) r for the first commitment, which opens to the same value at beta.
fn commitment_after_challenge<PC: TestPC>(folded: bool, num_commitments: usize) {
  let s = Setup::<PC>::new(folded, num_commitments);

  // Control: without the binding the attack succeeds. The seed fixes c_mu and the advice commitments, and
  // hence alpha and beta.
  let (_, _, alpha, beta) = s.prove_unbound(&s.polys, 3);
  let f = forge(&s.polys[0], beta);
  let mut polys = s.polys.clone();
  polys[0] = f.clone();
  let mut coms = s.coms.clone();
  coms[0] = s.commit(&f, s.blinds[0]);
  let (proof, opening, alpha_2, beta_2) = s.prove_unbound(&polys, 3);
  assert_eq!((alpha, beta), (alpha_2, beta_2));
  assert!(s.verifies_unbound(&coms, &proof, &opening), "the control attack should succeed without the binding");

  // With the binding: same steps, same seed.
  let (proof, _, beta) = s.prove(3);
  s.verify(&s.coms, &proof).unwrap();
  let f = forge(&s.polys[0], beta);
  polys[0] = f.clone();
  coms[0] = s.commit(&f, s.blinds[0]);
  // (a) the honest proof does not verify against another commitment with the same opening at beta;
  assert!(s.verify(&coms, &proof).is_err());
  // (b) proving again with f moves beta, so f no longer agrees with the circuit's weights.
  let (proof_f, _, beta_f) = s.prove_with(&s.circuit, &coms, &polys, &s.blinds, &s.mask, 3);
  assert_ne!(beta, beta_f);
  s.assert_link_mismatch(s.verify(&coms, &proof_f));
}

/// The order of the commitments, and of the powers of alpha, is part of the statement.
fn order<PC: TestPC>(folded: bool) {
  let s = Setup::<PC>::new(folded, 3);
  let (proof, _, _) = s.prove(3);
  // The verifier is given two commitments swapped.
  assert!(s.verify(&swap(&s.coms, 0, 1), &proof).is_err());
  // The prover claims the swapped statement and opens it consistently (w_2 under alpha, w_1 under alpha^2),
  // but the circuit evaluates w_1 under alpha.
  let (polys, blinds, coms) = (swap(&s.polys, 0, 1), swap(&s.blinds, 0, 1), swap(&s.coms, 0, 1));
  let (proof, _, _) = s.prove_with(&s.circuit, &coms, &polys, &blinds, &s.mask, 3);
  s.assert_link_mismatch(s.verify(&coms, &proof));
  // The prover keeps the statement but combines the opening with the powers of alpha in another order.
  let (proof, _, _) = s.prove_with(&s.circuit, &s.coms, &polys, &blinds, &s.mask, 3);
  assert!(s.verify(&s.coms, &proof).is_err());
  // The circuit holds the first two weight vectors in each other's columns.
  let circuit = TinyCircuit { weights: swap(&s.circuit.weights, 0, 1), ..s.circuit.clone() };
  let (proof, _, _) = s.prove_with(&circuit, &s.coms, &s.polys, &s.blinds, &s.mask, 3);
  s.assert_link_mismatch(s.verify(&s.coms, &proof));
}

/// A commitment to other weights than the circuit's is rejected, and so is an accumulator that agrees
/// with the commitments but not with the circuit's weight cells (the Horner gate), or that hides an extra
/// coefficient in the zero padding (the copy constraints of the padding).
fn different_weights<PC: TestPC>(folded: bool, num_commitments: usize) {
  let s = Setup::<PC>::new(folded, num_commitments);
  let t = num_commitments - 1;
  let mut polys = s.polys.clone();
  polys[t].values[5] += F::<PC>::ONE;
  let mut coms = s.coms.clone();
  coms[t] = s.commit(&polys[t], s.blinds[t]);
  let (proof, _, _) = s.prove_with(&s.circuit, &coms, &polys, &s.blinds, &s.mask, 3);
  s.assert_link_mismatch(s.verify(&coms, &proof));

  let other: Vec<Vec<F<PC>>> = polys.iter().map(|p| p.values.clone()).collect();
  let circuit = TinyCircuit { acc_weights: Some(other), ..s.circuit.clone() };
  let (proof, _, _) = s.prove_with(&circuit, &coms, &polys, &s.blinds, &s.mask, 3);
  s.assert_circuit_failure(s.verify(&coms, &proof));

  // An extra coefficient where the (keygen) circuit has padding: in the cells, the accumulator and the
  // commitment, so that only the copy constraint of the padding cell is violated.
  let mut polys = s.polys.clone();
  polys[t].values.push(F::<PC>::ONE);
  let mut weights = s.circuit.weights.clone();
  weights[t].push(F::<PC>::ONE);
  let rows = |w: &Vec<Vec<F<PC>>>| w.iter().map(|w| (w.len() + COLS - 1) / COLS).max().unwrap();
  assert_eq!(rows(&weights), rows(&s.circuit.weights), "the extra coefficient must fall into the padding");
  let mut coms = s.coms.clone();
  coms[t] = s.commit(&polys[t], s.blinds[t]);
  let circuit = TinyCircuit { weights, ..s.circuit.clone() };
  let (proof, _, _) = s.prove_with(&circuit, &coms, &polys, &s.blinds, &s.mask, 3);
  s.assert_circuit_failure(s.verify(&coms, &proof));
}

/// The mask in the circuit must be the committed one: a circuit with another mask is rejected by the
/// CP-link check, and an accumulator that uses the committed mask while the mask cell holds another one is
/// rejected by the mask gate.
fn mask<PC: TestPC>(folded: bool, num_commitments: usize) {
  let s = Setup::<PC>::new(folded, num_commitments);
  let circuit = TinyCircuit { mask: s.circuit.mask + F::<PC>::ONE, ..s.circuit.clone() };
  let (proof, _, _) = s.prove_with(&circuit, &s.coms, &s.polys, &s.blinds, &s.mask, 3);
  s.assert_link_mismatch(s.verify(&s.coms, &proof));

  let circuit = TinyCircuit { mask: s.circuit.mask + F::<PC>::ONE, acc_mask: Some(s.circuit.mask), ..s.circuit.clone() };
  let (proof, _, _) = s.prove_with(&circuit, &s.coms, &s.polys, &s.blinds, &s.mask, 3);
  s.assert_circuit_failure(s.verify(&s.coms, &proof));
}

/// With hiding KZG params every opening ends with the element pi, which the plain protocol does not have:
/// halo2's multi-open (SHPLONK) and, standalone, the weight opening (GWC), so the proof is one point longer
/// folded and two standalone. Another final pi, or none, is rejected.
fn opening_element(folded: bool, num_commitments: usize) {
  use group::{prime::PrimeCurveAffine, GroupEncoding};
  use halo2curves::bn256::G1Affine;
  let s = Setup::<Kzg>::new(folded, num_commitments);
  let (proof, _, _) = s.prove(3);
  s.verify(&s.coms, &proof).unwrap();
  let plain = Setup::<Kzg>::new_with(folded, num_commitments, false);
  let (plain_proof, _, _) = plain.prove(3);
  plain.verify(&plain.coms, &plain_proof).unwrap();
  assert_eq!(proof.len(), plain_proof.len() + if folded { 32 } else { 64 });

  let at = proof.len() - 32;
  let mut repr = <G1Affine as GroupEncoding>::Repr::default();
  repr.as_mut().copy_from_slice(&proof[at..]);
  let pi = G1Affine::from_bytes(&repr).unwrap();
  let other: G1Affine = (pi + G1Affine::generator()).into();
  let mut bad = proof.clone();
  bad[at..].copy_from_slice(other.to_bytes().as_ref());
  match (folded, s.verify(&s.coms, &bad)) {
    (true, Err(LinkError::Circuit(_))) | (false, Err(LinkError::WeightOpening(_))) => {}
    (_, res) => panic!("another pi was not rejected by the opening: {:?}", res),
  }
  assert!(s.verify(&s.coms, &proof[..at]).is_err(), "a proof without pi was accepted");
}

/// Zero knowledge with KZG. A verifier who guesses the right weights w_t can test the guess (a) against the
/// commitments, by recommitting to w_t, and (b) against the proof, by checking c_mu = [rho - sum_t alpha^t
/// w_t(beta)]G1, i.e. that c_mu commits to the unmasked rho. With plain KZG params (the control; the masked
/// protocol before the hiding commitments) both tests confirm the guess; with hiding params neither does.
fn zero_knowledge_kzg(folded: bool, num_commitments: usize) {
  for hiding in [false, true] {
    let s = Setup::<Kzg>::new_with(folded, num_commitments, hiding);
    let (proof, alpha, beta) = s.prove(3);
    s.verify(&s.coms, &proof).unwrap();
    let link_params = s.weight_params.as_ref().unwrap_or(&s.params);
    let plain_commit = |poly: &Poly<F<Kzg>>| Kzg::commit(link_params, poly, Blind::default());
    let guess: Vec<Poly<F<Kzg>>> = s.circuit.weights.iter().cloned().map(Polynomial::from_coefficients_vec).collect();
    // (a)
    let recommit = guess.iter().zip(&s.coms).all(|(w, c)| plain_commit(w) == *c);
    // (b) The proof verifies, so the rho it carries is the opening of c = c_mu + sum_t alpha^t c_t at beta.
    let combine = |polys: &[Poly<F<Kzg>>]| polys.iter().rev().fold(F::<Kzg>::ZERO, |acc, p| (acc + p.evaluate(beta)) * alpha);
    let rho = s.mask.evaluate(beta) + combine(&s.polys);
    let c_mu = ReadTranscript::<<Kzg as LinkPC>::Curve>::init(&proof[..]).read_point().unwrap();
    let unmasked = plain_commit(&Polynomial::from_coefficients_vec(vec![rho - combine(&guess)])) == c_mu;
    assert_eq!((recommit, unmasked), (!hiding, !hiding), "hiding commitments: {}", hiding);
  }
}

macro_rules! link_tests {
  ($($name:ident: $test:expr;)*) => {
    $(#[test] fn $name() { $test })*
  };
}

link_tests! {
  honest_ipa_circuit_params: honest::<IpaLink>(true, 1);
  honest_ipa_weight_params: honest::<IpaLink>(false, 1);
  honest_kzg_folded: honest::<Kzg>(true, 1);
  honest_kzg_standalone: honest::<Kzg>(false, 1);
  commitment_after_challenge_ipa_circuit_params: commitment_after_challenge::<IpaLink>(true, 1);
  commitment_after_challenge_ipa_weight_params: commitment_after_challenge::<IpaLink>(false, 1);
  commitment_after_challenge_kzg_folded: commitment_after_challenge::<Kzg>(true, 1);
  commitment_after_challenge_kzg_standalone: commitment_after_challenge::<Kzg>(false, 1);
  different_weights_ipa_circuit_params: different_weights::<IpaLink>(true, 1);
  different_weights_kzg_standalone: different_weights::<Kzg>(false, 1);
  mask_ipa_circuit_params: mask::<IpaLink>(true, 1);
  mask_kzg_standalone: mask::<Kzg>(false, 1);
  opening_element_kzg_folded: opening_element(true, 1);
  opening_element_kzg_standalone: opening_element(false, 1);
  zero_knowledge_kzg_folded: zero_knowledge_kzg(true, 1);
  zero_knowledge_kzg_standalone: zero_knowledge_kzg(false, 1);

  ell3_honest_ipa_circuit_params: honest::<IpaLink>(true, 3);
  ell3_honest_ipa_weight_params: honest::<IpaLink>(false, 3);
  ell3_honest_kzg_folded: honest::<Kzg>(true, 3);
  ell3_honest_kzg_standalone: honest::<Kzg>(false, 3);
  ell3_order_ipa_circuit_params: order::<IpaLink>(true);
  ell3_order_ipa_weight_params: order::<IpaLink>(false);
  ell3_order_kzg_folded: order::<Kzg>(true);
  ell3_order_kzg_standalone: order::<Kzg>(false);
  ell3_different_weights_ipa_circuit_params: different_weights::<IpaLink>(true, 3);
  ell3_different_weights_ipa_weight_params: different_weights::<IpaLink>(false, 3);
  ell3_different_weights_kzg_folded: different_weights::<Kzg>(true, 3);
  ell3_different_weights_kzg_standalone: different_weights::<Kzg>(false, 3);
  ell3_mask_ipa_circuit_params: mask::<IpaLink>(true, 3);
  ell3_mask_ipa_weight_params: mask::<IpaLink>(false, 3);
  ell3_mask_kzg_folded: mask::<Kzg>(true, 3);
  ell3_mask_kzg_standalone: mask::<Kzg>(false, 3);
  ell3_opening_element_kzg_folded: opening_element(true, 3);
  ell3_opening_element_kzg_standalone: opening_element(false, 3);
  ell3_zero_knowledge_kzg_folded: zero_knowledge_kzg(true, 3);
  ell3_zero_knowledge_kzg_standalone: zero_knowledge_kzg(false, 3);
  ell3_commitment_after_challenge_ipa_circuit_params: commitment_after_challenge::<IpaLink>(true, 3);
  ell3_commitment_after_challenge_ipa_weight_params: commitment_after_challenge::<IpaLink>(false, 3);
  ell3_commitment_after_challenge_kzg_folded: commitment_after_challenge::<Kzg>(true, 3);
  ell3_commitment_after_challenge_kzg_standalone: commitment_after_challenge::<Kzg>(false, 3);
}

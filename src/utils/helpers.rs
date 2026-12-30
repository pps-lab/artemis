use std::time::Duration;
use std::{marker::PhantomData, time::Instant};
use std::fmt::Debug;
use commitment::Prover;
use crate::utils::lazy_b_matrix::LazyBMatrix;
use ff::{Field, WithSmallOrderMulGroup, FromUniformBytes};
use halo2_proofs::helpers::SerdePrimeField;
use halo2_proofs::plonk::Error;
use halo2_proofs::poly::commitment::Blind;
use group::{Curve, GroupEncoding};
use halo2_proofs::poly::kzg::strategy::AccumulatorStrategy;
use halo2_proofs::poly::*;
use halo2_proofs::arithmetic::eval_polynomial;
use halo2_proofs::poly::commitment::Verifier;
use halo2_proofs::poly::commitment::CommitmentScheme;
use group::prime::PrimeCurveAffine;
use group::Group;
use halo2_proofs::poly::kzg::multiopen::VerifierSHPLONK;
use halo2_proofs::transcript::*;
use halo2_proofs::poly::commitment::ParamsProver;
use halo2_proofs::{
  circuit::{AssignedCell, Value}, halo2curves::ff::PrimeField, helpers::SerdeCurveAffine, poly::{kzg::commitment::ParamsKZG, Coeff, EvaluationDomain, Polynomial}
};
use halo2curves::pairing::{Engine, MillerLoopResult, MultiMillerLoop};
use halo2curves::serde::SerdeObject;
use kzg::commitment::KZGCommitmentScheme;
use kzg::multiopen::ProverSHPLONK;
use ndarray::{Array, IxDyn};
use num_bigint::BigUint;
use rand_core::OsRng;
use rayon::{iter::{IntoParallelIterator, ParallelIterator}, slice::ParallelSlice};
use std::ops::Mul;
use halo2_proofs::poly::ipa::commitment::ParamsIPA;
use halo2curves::pasta::EqAffine;
use crate::{gadgets::gadget::convert_to_u128, model::PUBLIC_VALS};

// TODO: this is very bad
pub const RAND_START_IDX: i64 = i64::MIN;
pub const NUM_RANDOMS: i64 = 20001;

// Conversion / printing functions
pub fn convert_to_bigint<F: PrimeField>(x: Value<F>) -> BigUint {
  let mut big = Default::default();
  x.map(|x| {
    big = BigUint::from_bytes_le(x.to_repr().as_ref());
  });
  big
}

pub fn convert_pos_int<F: PrimeField>(x: Value<F>) -> i128 {
  let bias = 1 << 60;
  let x_pos = x + Value::known(F::from(bias as u64));
  let mut outp: i128 = 0;
  x_pos.map(|x| {
    let x_pos = convert_to_u128(&x);
    let tmp = x_pos as i128 - bias;
    outp = tmp;
  });
  return outp;
}

pub fn print_pos_int<F: PrimeField>(prefix: &str, x: Value<F>, scale_factor: u64) {
  let tmp = convert_pos_int(x);
  let tmp_float = tmp as f64 / scale_factor as f64;
  //println!("{} x: {} ({})", prefix, tmp, tmp_float);
}

pub fn print_assigned_arr<F: PrimeField>(
  prefix: &str,
  arr: &Vec<&AssignedCell<F, F>>,
  scale_factor: u64,
) {
  for (idx, x) in arr.iter().enumerate() {
    print_pos_int(
      &format!("{}[{}]", prefix, idx),
      x.value().map(|x: &F| x.to_owned()),
      scale_factor,
    );
  }
}

pub fn verify1<P: Engine + Debug> (
  cprimes: &Vec<P::G1>,
  chats: &Vec<P::G1>,
  ds: &Vec<P::G1>,
  //ck: CS2_PP<P>,
  params: &ParamsKZG<P>,
  z_coms: &Vec<P::G2>,
  zhat_coms: &Vec<P::G2>,
  wcom: P::G1,
  bigc: P::G1,
  d: P::G1,
  x: P::Scalar,
  z: P::Scalar,
) -> Duration {
  let verifier_timer = Instant::now();
  let l = cprimes.len();
  // First CPlink1 check:
  for i in 0..l {
      let term1 = P::pairing(&chats[i].to_affine(), &params.g2());
      let term2 = P::pairing(&ds[i].to_affine(), &z_coms[i].to_affine());
      let term3 = P::pairing(&cprimes[i].to_affine(), &params.g2());
      assert_eq!(term1, term2 + term3);
  }

  // Second CPLink1 check:
  let term1 = P::pairing(&wcom.to_affine(), &params.commit_g2(&Polynomial::from_coefficients_vec(vec![-x, P::Scalar::ONE])).to_affine());
  let term2 = P::pairing(&bigc.to_affine(), &params.g2());
  let term3 = P::pairing(&d.to_affine(), &zhat_coms[l].to_affine());
  let term4 = {
      let mut sum = <P>::Gt::identity();
      for i in 0..l {
          sum = sum + P::pairing(&cprimes[i].to_affine(), &zhat_coms[i].to_affine());
      }
      sum
  };
  let term5 = P::pairing(&params.commit_g1(&Polynomial::from_coefficients_vec(vec![z])).to_affine(), &params.s_g2());

  let lhs = term1 + term3 + term4 + term5;
  let rhs = term2;
  assert_eq!(lhs, rhs);
  println!("CPLINK1: Verifier time: {:?}", verifier_timer.elapsed());
  verifier_timer.elapsed()
}

fn verify<
        'a,
        'params,
        Scheme: CommitmentScheme,
        V: Verifier<'params, Scheme>,
        E: EncodedChallenge<Scheme::Curve>,
        T: TranscriptReadBuffer<&'a [u8], Scheme::Curve, E>,
        Strategy: VerificationStrategy<'params, Scheme, V, Output = Strategy>,
    >(
        params: &'params Scheme::ParamsVerifier,
        proof: &'a [u8],
        poly_coms: Vec<Scheme::Curve>,
        points: Vec<Scheme::Scalar>,
        evals: Vec<Scheme::Scalar>,
    ) {
    let verifier = V::new(params);

    let mut transcript = T::init(proof);

    let queries = poly_coms.iter().zip(evals).zip(points).map(|((poly_com, eval), point)| VerifierQuery::new_commitment(poly_com, point, eval)).collect::<Vec<_>>();

    let queries = queries.clone();

    {
        let strategy = Strategy::new(params);
        let strategy = strategy
            .process(|msm_accumulator: <V as Verifier<'params, Scheme>>::MSMAccumulator | {
                verifier
                    .verify_proof(&mut transcript, queries.clone(), msm_accumulator)
                    .map_err(|_| Error::Opening)
            })
            .unwrap();
        //println!("Strat: {:?}", strategy.finalize());
        assert!(strategy.finalize());
    }
}
fn create_proof<
    'params,
    Scheme: CommitmentScheme,
    P: Prover<'params, Scheme>,
    E: EncodedChallenge<Scheme::Curve>,
    T: TranscriptWriterBuffer<Vec<u8>, Scheme::Curve, E>,
>(
    params: &'params Scheme::ParamsProver,
    polys: Vec<Polynomial<Scheme::Scalar, Coeff>>,
    blinds: Vec<Scheme::Scalar>,
    points: Vec<Scheme::Scalar>,
) -> (Vec<u8>, Vec<Scheme::Scalar>)
where
    Scheme::Scalar: WithSmallOrderMulGroup<3>,
{

    let mut transcript = T::init(vec![]);
    let evals = polys.iter().zip(points.clone()).map(|(poly, point)| eval_polynomial(poly, point)).collect::<Vec<_>>();
    // The blinds of the commitments (hiding KZG, see `HidingKZG`), which the opening needs.
    let queries = polys.iter().zip(blinds).zip(points).map(|((poly, blind), point)|
        ProverQuery{
        point, 
        poly, 
        blind: Blind(blind),
    }).collect::<Vec<_>>();
    
    let prover = P::new(params);
    prover
        .create_proof(&mut OsRng, &mut transcript, queries)
        .unwrap();

    (transcript.finalize(), evals)
}

pub fn cplink2<E: Engine<Scalar: WithSmallOrderMulGroup<3> + Ord + FromUniformBytes<64> + SerdePrimeField, G1Affine: SerdeCurveAffine, G2Affine: SerdeCurveAffine> + Debug + MultiMillerLoop>(
  thetas: Vec<E::Scalar>, 
  HH: EvaluationDomain<E::Scalar>, 
  u: Polynomial<E::Scalar, Coeff>, 
  z_v: Polynomial<E::Scalar, Coeff>,
  z_v_com: E::G2,
  u_com: E::G1,
  u_blind: E::Scalar,
  //ck: CS2_PP<E>,
  params: ParamsKZG<E>,
) -> (Vec<Polynomial<<E as Engine>::Scalar, Coeff>>, Vec<<E as Engine>::G1>, Vec<E::Scalar>, Duration, Duration, usize) {
  // Hiding KZG (see `HidingKZG`): u_com = Com(u; u_blind), and the commitments to h_j and u'_j get fresh blinds;
  // the openings use the blinds (z_v is public, blind 0). Returns u'_j, their commitments and blinds.
  assert!(params.hiding().is_some(), "CP_link2 needs hiding KZG params");
  let cplink2_timer = Instant::now();
  let rng = &mut OsRng;
  let l = thetas.len();
  let betas = (0..l).map(|_| Polynomial::<E::Scalar, Coeff>::from_coefficients_vec(vec![E::Scalar::random(rng.clone()); 3])).collect::<Vec<_>>();
  let us = vec![u.clone(); thetas.len()];
  // theta shifts: u'_j(X) = u(X / theta_j), i.e. coefficient i is scaled by theta_j^{-i}
  let theta_pows = thetas.iter().map(|theta| {
      let mut pows = vec![E::Scalar::ONE];
      for i in 1..HH.get_n() as usize {
          pows.push(pows[i - 1] * theta);
      }
      pows
  }).collect::<Vec<_>>();
  let theta_inv_pows = thetas.iter().map(|theta| {
      let theta_inv = theta.invert().unwrap();
      let mut pows = vec![E::Scalar::ONE];
      for i in 1..HH.get_n() as usize {
          pows.push(pows[i - 1] * theta_inv);
      }
      pows
  }).collect::<Vec<_>>();

  let uprimes: Vec<Polynomial<E::Scalar, Coeff>> = theta_inv_pows.iter().map(|pows| {
      let shifted_coeffs = u.values.iter().zip(pows.iter()).map(|(coeff, pow)| *coeff * pow).collect::<Vec<_>>();
      Polynomial::from_coefficients_vec(shifted_coeffs)
  }).collect::<Vec<_>>();

  let hs: Vec<Polynomial<E::Scalar, Coeff>> = us.iter().zip(uprimes.clone()).zip(theta_pows).map(|((u, uprime), pow)| {
      let coeffs = uprime.values;
      let shifted_coeffs = coeffs.iter().zip(pow).map(|(coeff, pow)| *coeff * pow).collect::<Vec<_>>();
      let uprime_shift = Polynomial::from_coefficients_vec(shifted_coeffs);
      //let (h, r) = (u.clone() - &uprime_shift).divide_with_q_and_r(&z_v).unwrap();
      let (h, r) = poly_divmod(&(u.clone() - &uprime_shift), &z_v);
      //assert!(r.is_zero());
      h
  }).collect::<Vec<_>>();

  let h_blinds = hs.iter().map(|_| E::Scalar::random(rng.clone())).collect::<Vec<_>>();
  let h_coms = hs.iter().zip(&h_blinds).map(|(h, blind)| params.commit(&h, Blind(*blind))).collect::<Vec<_>>();
  let zv_com = params.commit_g1(&z_v);
  // All u_j are the same polynomial u: commit once and reuse the commitment.
  let u_coms = vec![u_com; us.len()];
  let uprime_blinds = uprimes.iter().map(|_| E::Scalar::random(rng.clone())).collect::<Vec<_>>();
  let uprime_coms = uprimes.iter().zip(&uprime_blinds).map(|(uprime, blind)| params.commit(&uprime, Blind(*blind)).to_affine()).collect::<Vec<_>>();
  // eval hjs on rho 
  // eval zv on rho
  // eval ujs on rho
  // eval ujprimes on rho*theta 
  let rho = E::Scalar::random(rng.clone());
  let h_evals = hs.iter().map(|h| h.evaluate(rho)).collect::<Vec<_>>();
  let zv_eval = z_v.evaluate(rho);
  let u_evals = us.iter().map(|u| u.evaluate(rho)).collect::<Vec<_>>();
  let rho_thetas = thetas.iter().map(|theta| rho * theta).collect::<Vec<_>>();
  let uprime_evals = uprimes.iter().zip(rho_thetas.clone()).map(|(uprime, rho_theta)| uprime.evaluate(rho_theta)).collect::<Vec<_>>();
  let rho_evals = [h_evals.clone(), vec![zv_eval], u_evals.clone()].concat();
  let polys = [hs.clone(), vec![z_v], us].concat();
  let poly_blinds = [h_blinds, vec![E::Scalar::ZERO], vec![u_blind; l]].concat();
  let poly_coms = [h_coms, vec![zv_com], u_coms].concat();
  let mut poly_coms_affine =  vec![E::G1Affine::identity(); poly_coms.len()];
  E::G1::batch_normalize(poly_coms.as_slice(), &mut poly_coms_affine);

  //Proofs at rho
  let (proof_1, evals_1) = create_proof::<
      KZGCommitmentScheme<E>, 
      ProverSHPLONK<E>, _, 
      Blake2bWrite<_, _, 
      Challenge255<_>>
  >(&params, polys.clone(), poly_blinds, vec![rho; polys.len()]);

  //Proofs at rho * theta
  let (proof_2, evals) = create_proof::<
      KZGCommitmentScheme<E>, 
      ProverSHPLONK<E>, _, 
      Blake2bWrite<_, _, 
      Challenge255<_>>
  >(&params, uprimes.clone(), uprime_blinds.clone(), rho_thetas.clone());
  
  let prover_time = cplink2_timer.elapsed();
  println!("CPLINK2: Prover time: {:?}", prover_time);

  let verifier_params = params.verifier_params();

  verify::<
      KZGCommitmentScheme<E>,
      VerifierSHPLONK<_>,
      _,
      Blake2bRead<_, _, Challenge255<_>>,
      AccumulatorStrategy<_>,
  >(verifier_params, &proof_1[..], poly_coms_affine.clone(), vec![rho; polys.len()], rho_evals.clone());
  // Proof elements (compressed points, like the halo2 transcript): the l commitments to h_j and the l
  // commitments to u'_j, the evaluations h_j(rho), u(rho), u'_j(rho*theta_j) (z_v(rho) is recomputed by
  // the verifier; u's commitment is part of the statement) and the two batched opening proofs.
  let point_len = E::G1Affine::identity().to_bytes().as_ref().len();
  let scalar_len = E::Scalar::ZERO.to_raw_bytes().len();
  let mut proof_size = hs.len() * point_len + h_evals.len() * scalar_len + scalar_len;
  proof_size += proof_1.len() + proof_2.len();
  verify::<
      KZGCommitmentScheme<E>,
      VerifierSHPLONK<_>,
      _,
      Blake2bRead<_, _, Challenge255<_>>,
      AccumulatorStrategy<_>,
  >(verifier_params, &proof_2[..], uprime_coms.clone(), rho_thetas, uprime_evals.clone());
  proof_size += uprime_coms.len() * point_len + uprime_evals.len() * scalar_len;

  // The verifier checks the relation on the evaluations contained in the proof (it must not evaluate
  // the degree-2^k polynomials itself).
  for i in 0..hs.len() {
      let lhs = h_evals[i] * zv_eval;
      let rhs: E::Scalar = u_evals[i] - uprime_evals[i];
      assert_eq!(lhs, rhs);
  }

  let verifier_time = cplink2_timer.elapsed() - prover_time;
  println!("CPLINK2: Verifier time: {:?}", verifier_time);

  //println!("CPLINK2: Total time: {:?}", cplink2_timer.elapsed());
  let uprime_coms_projective = uprime_coms.iter().map(|uprime_com| uprime_com.to_curve()).collect(); 
  (uprimes, uprime_coms_projective, uprime_blinds, prover_time, verifier_time, proof_size)
}

pub fn cplink1<E: Engine<Scalar: WithSmallOrderMulGroup<3> + Ord, G1Affine: SerdeCurveAffine, G2Affine: SerdeCurveAffine> + Debug>(
  uprimes: Vec<Polynomial<E::Scalar, Coeff>>,
  zs: Vec<Polynomial<E::Scalar, Coeff>>,
  zhats: Vec<Polynomial<E::Scalar, Coeff>>,
  poly: Polynomial<E::Scalar, Coeff>,
  params: ParamsKZG<E>,
  //ck: CS2_PP<E>,
  z_last: Polynomial<E::Scalar, Coeff>,
  HH: EvaluationDomain<E::Scalar>,
) -> (
  Vec<E::G1>,
  Vec<E::G1>,
  Vec<E::G1>,
  E::G1,
  E::G1,
  E::G1,
  E::Scalar,
  E::Scalar,
  Duration
) {
  let cplink1_timer = Instant::now();
  let qus_timer = Instant::now();
  let l = uprimes.len();
  let HH_vals: Vec<E::Scalar> = powers(HH.get_omega()).take(10).collect();

  let rng = OsRng;
  let (uhats, qs) = {
      let mut uvec = vec![];
      let mut qvec = vec![];
      for i in 0..l {
          //let (q, r) = uprimes[i].clone().divide_with_q_and_r(&zs[i].clone()).unwrap();
          let (q, r) = poly_divmod(&uprimes[i], &zs[i]);    
          uvec.push(r);
          qvec.push(q);

      }
      (uvec, qvec)
  };

  let bigqu_timer = Instant::now();
  let sum = {
      let mut sum = Polynomial::<E::Scalar, Coeff>::zero();
      for i in 0..l {
          sum = sum + &(zhats[i].clone() * &uhats[i].clone());
      }
      sum
  };

  let mut vanishing = vec![E::Scalar::ZERO; HH.get_n() as usize + 1];
  vanishing[0] = -E::Scalar::ONE;
  vanishing[HH.get_n() as usize] = E::Scalar::ONE;
  let vanishing_poly = HH.coeff_from_vec(vanishing);

  let q = poly.clone() - &sum;
  //let (q, r) = q.divide_with_q_and_r(&zhats[l]).unwrap();
  let (q, r) = poly_divmod(&q, &zhats[l]);
  let sum: u32 = r.iter().map(|x| if x.is_zero_vartime() {0} else {1}).sum::<u32>();
  println!("sum: {:?}", sum);
  assert!(r.is_zero(), "R value:");



  let gammas = (0..l).map(|_| E::Scalar::ZERO).collect::<Vec<_>>();
  let os = (0..l).map(|_| E::Scalar::ZERO).collect::<Vec<_>>();
  let oprimes = (0..l).map(|i| zs[i].clone() * &Polynomial::from_coefficients_vec(vec![gammas[i]]) + &Polynomial::from_coefficients_vec(vec![os[i]])).collect::<Vec<_>>();

  let commit_timer = Instant::now();
  let bigc = params.commit_g1(&poly);
  //let bigc = eval_on_pnt_in_grp::<E::G1, E>(&poly, &ck.pws_g1);

  let chats = (0..l).map(|i| {
      //let ucom = eval_on_pnt_in_grp::<E::G1, E>(&uprimes[i], &ck.pws_g1);
      let ucom = params.commit_g1(&uprimes[i]);
      ucom
  }).collect::<Vec<_>>();

  let cprimes = (0..l).map(|i| {
      //let uhatcom = eval_on_pnt_in_grp::<E::G1, E>(&uhats[i], &ck.pws_g1);
      let uhatcom = params.commit_g1(&uhats[i]);
      //let oprimecom = eval_on_pnt_in_grp::<E::G1, E>(&oprimes[i], &ck.pws_rando);
      let oprimecom = params.commit_g1(&oprimes[i]);
      uhatcom + oprimecom
  }).collect::<Vec<_>>();

  let ds = (0..l).map(|i| {
      //let qcom = eval_on_pnt_in_grp::<E::G1, E>(&qs[i], &ck.pws_g1);
      let qcom = params.commit_g1(&qs[i]);
      //let gammacom = eval_on_pnt_in_grp::<E::G1, E>(&Polynomial::from_coefficients_vec(vec![gammas[i]]), &ck.pws_rando);
      let gammacom = params.commit_g1(&Polynomial::from_coefficients_vec(vec![gammas[i]]));
      qcom - gammacom
  }).collect::<Vec<_>>();

  let beta = Polynomial::<E::Scalar, Coeff>::zero();
  //let d = eval_on_pnt_in_grp::<E::G1, E>(&q, &ck.pws_g1) + eval_on_pnt_in_grp::<E::G1, E>(&beta, &ck.pws_rando);
  let d = params.commit_g1(&q) + params.commit_g1(&beta);
  //println!("Commitment time: {:?}", commit_timer.elapsed());

  let x = E::Scalar::random(&mut OsRng);
  let mut osum = Polynomial::<E::Scalar, Coeff>::zero();
  for i in 0..l {
      osum = osum + &(Polynomial::from_coefficients_vec(vec![os[i]]) * &zhats[i]);
  }
  let otilde = Polynomial::zero() - &(beta * &zhats[l] + &osum);
  let zz = otilde.evaluate(x);
  let (w, rem) = (otilde - &Polynomial::from_coefficients_vec(vec![zz])).divide_with_q_and_r(&Polynomial::from_coefficients_vec(vec![-x, E::Scalar::ONE])).unwrap();
  //let wcom = eval_on_pnt_in_grp::<E::G1, E>(&w, &ck.pws_rando);
  let wcom = params.commit_g1(&w);
  println!("CPLINK1: Prover time: {:?}", cplink1_timer.elapsed());
  let prover_time = cplink1_timer.elapsed();
  (chats, ds, cprimes, wcom, bigc, d, x, zz, prover_time)
}

pub fn setup<E: Engine<Scalar: WithSmallOrderMulGroup<3>, G1Affine: SerdeCurveAffine, G2Affine: SerdeCurveAffine> + Debug>
(
    col_size: u32,
    witness_size: usize,
    l: usize,
    params: &ParamsKZG<E>
) -> (
    //CS2_PP<E>,
    EvaluationDomain<E::Scalar>,
    Vec<E::Scalar>,
    Vec<Polynomial<E::Scalar, Coeff>>,
    Polynomial<E::Scalar, Coeff>,
    Polynomial<E::Scalar, Coeff>,
    Vec<Polynomial<E::Scalar, Coeff>>,
    Vec<E::G2>,
    Vec<E::G2>
) {
    let setuptimer = Instant::now();

    let HH = EvaluationDomain::<E::Scalar>::new(1, col_size);
    //let HH = Radix2EvaluationDomain::new(col_size).unwrap();
    let n = 2u32.pow(col_size);
    let rng = OsRng;
    let size = (witness_size + l - 1) / l;
    println!("Witness size {}, size: {}, Columns size {}, Columns {}", witness_size, size, col_size, l);
    //let ck = keygen2::<E>(n * 2);
    let HH_vals = powers(HH.get_omega()).take(n as usize).collect::<Vec<_>>();
    let thetas = (0..l).map(|x| HH_vals[x * size].invert().unwrap()).collect::<Vec<_>>();
    let params_time = setuptimer.elapsed();
    println!("SETUP: Parameters time: {:?}", params_time);

    let mut vanishing = vec![E::Scalar::ZERO; HH.get_n() as usize + 1];
    vanishing[0] = -E::Scalar::ONE;
    vanishing[HH.get_n() as usize] = E::Scalar::ONE;
    let vanishing_poly = HH.coeff_from_vec(vanishing);

    let zs = (0..l).map(|x| vanishing_on_set(&HH_vals[x * size..(x + 1) * size].to_vec())).collect::<Vec<_>>();
    let z_v = zs[0].clone();
    let z_last = vanishing_on_set(&HH_vals[(l * size + 1)..].to_vec());

    //println!("Vanishing poly: {:?}", vanishing_poly);
    //let (z_whole, r_whole) = vanishing_poly.divide_with_q_and_r(&Polynomial::from(z_last.clone())).unwrap();
    let (z_whole, r_whole) = poly_divmod(&vanishing_poly, &z_last);  
    //let z_whole = z_last.clone();
    assert!(r_whole.is_zero(), "value: {:?}", r_whole);

    let mut zhats = (0..l).map(|i| {
        let mut vals = vec![E::Scalar::ZERO; i * size];
        let ones = vec![E::Scalar::ONE; size];
        vals.extend(ones);
        let poly = HH.lagrange_to_coeff(HH.lagrange_from_vec(vals));
        //println!("Poly: {:?}", poly);
        poly
    }).collect::<Vec<_>>();

    let polynomial_time = setuptimer.elapsed();
    println!("SETUP: Polynomials time: {:?}", polynomial_time - params_time);
    //let z_coms = zs.iter().map(|z| eval_on_pnt_in_grp2::<E::G2, E>(&z, &ck.pws_g2)).collect::<Vec<_>>();
    let z_coms = zs.iter().map(|z| params.commit_g2(&z)).collect::<Vec<_>>();
    zhats.push(z_whole);
    //let zhat_coms = zhats.iter().map(|z| eval_on_pnt_in_grp2::<E::G2, E>(&z, &ck.pws_g2)).collect::<Vec<_>>();
    let zhat_coms = zhats.iter().map(|z| params.commit_g2(z)).collect::<Vec<_>>();
    let commitments_time = setuptimer.elapsed();
    println!("SETUP: Commitments time: {:?}", commitments_time - polynomial_time);
    println!("SETUP: Total time: {:?}", setuptimer.elapsed());
    (HH, thetas, zs, z_v, z_last, zhats, z_coms, zhat_coms)
}

/// One column of Lunar's / Apollo's CP_link_1 ("lite": without Lunar's own randomizers), on hiding KZG
/// (`HidingKZG`: every commitment is Com(p; r) = [p(tau)]G1 + r h). Statement: the weight commitment
/// `chat` = Com(u; r_u) and the advice commitment `bigc` = Com(a; r_a). The proof shows that u and a agree on
/// the rows where Z vanishes: u = q_small Z + uhat and a = q Z + uhat, with cprime = Com(uhat; r'),
/// d_small = Com(q_small; r_s) and d = Com(q; r_d) for fresh blinds. The two checks chat - cprime = Z d_small and
/// bigc - cprime = Z d hold up to multiples of h; they are batched with a Fiat-Shamir challenge x, and
/// pi = [(r_u - r') + x (r_a - r')]G1 - (r_s + x r_d) [Z(tau)]G1 is the h-part:
///   e(a, G2) e(b, [Z(tau)]G2) e(-pi, [gamma]G2) = 1,  a = chat - cprime + x (bigc - cprime),  b = -(d_small + x d).
/// cprime, d_small and d are uniform (fresh blinds) and pi is determined by them, so the proof hides u and a.
#[derive(Clone, Copy, Debug)]
pub struct CpLink1Proof<E: Engine> {
  pub cprime: E::G1,
  pub d_small: E::G1,
  pub d: E::G1,
  pub pi: E::G1,
}

impl<E: Engine> CpLink1Proof<E> {
  /// Proof elements (G1 points, sent compressed).
  pub const NUM_POINTS: usize = 4;
}

/// The batching challenge x of CP_link_1: a hash of the statement and the commitments of the proof.
fn cplink1_challenge<E: Engine<Scalar: FromUniformBytes<64>>>(chat: &E::G1, bigc: &E::G1, proof: &CpLink1Proof<E>) -> E::Scalar {
  let mut transcript = Blake2bWrite::<Vec<u8>, E::G1Affine, Challenge255<E::G1Affine>>::init(vec![]);
  for point in [chat, bigc, &proof.cprime, &proof.d_small, &proof.d] {
    transcript.common_point(point.to_affine()).unwrap();
  }
  *transcript.squeeze_challenge_scalar::<()>()
}

/// CP_link_1 prover (see [`CpLink1Proof`]). `z_g1` = [Z(tau)]G1 (setup). Needs hiding KZG params.
pub fn cplink1_lite<E: Engine<Scalar: WithSmallOrderMulGroup<3> + Ord + FromUniformBytes<64>, G1Affine: SerdeCurveAffine, G2Affine: SerdeCurveAffine> + Debug> (
  u: &Polynomial<E::Scalar, Coeff>,
  chat: &E::G1,
  chat_blind: E::Scalar,
  bigc: &E::G1,
  bigc_blind: E::Scalar,
  zdiv: &VanishingDivisor<E::Scalar>,
  z_g1: &E::G1,
  poly: &Polynomial<E::Scalar, Coeff>,
  params: &ParamsKZG<E>,
) -> (CpLink1Proof<E>, Duration) {
  assert!(params.hiding().is_some(), "CP_link1 needs hiding KZG params");
  let cplink1_timer = Instant::now();
  // u = q_small * z + uhat
  let (q_small, uhat) = zdiv.divmod(u);
  // poly agrees with uhat on the rows where z vanishes, so the division is exact (checked in debug builds).
  let q = zdiv.div_exact(&(poly.clone() - &uhat));

  let mut rng = OsRng;
  let (r_prime, r_small, r_d) = (E::Scalar::random(&mut rng), E::Scalar::random(&mut rng), E::Scalar::random(&mut rng));
  let mut proof = CpLink1Proof::<E> {
    cprime: params.commit(&uhat, Blind(r_prime)),
    d_small: params.commit(&q_small, Blind(r_small)),
    d: params.commit(&q, Blind(r_d)),
    pi: E::G1::identity(),
  };
  let x = cplink1_challenge::<E>(chat, bigc, &proof);
  proof.pi = params.get_g()[0] * (chat_blind - r_prime + x * (bigc_blind - r_prime)) - *z_g1 * (r_small + x * r_d);

  let proving_time = cplink1_timer.elapsed();
  println!("CPLINK1: Prover time: {:?}", proving_time);
  (proof, proving_time)
}

/// CP_link_1 verifier (see [`CpLink1Proof`]), timed; panics if the proof does not verify.
pub fn verify1_lite<P: MultiMillerLoop<Scalar: FromUniformBytes<64>> + Debug> (
  proof: &CpLink1Proof<P>,
  chat: P::G1,
  bigc: P::G1,
  params: &ParamsKZG<P>,
  z_com: P::G2,
) -> Duration {
  let verifier_timer = Instant::now();
  assert!(check1_lite(proof, chat, bigc, params, z_com), "CPLINK1: verification failed");
  let elapsed = verifier_timer.elapsed();
  println!("CPLINK1: Verifier time: {:?}", elapsed);
  elapsed
}

/// The CP_link_1 check (see [`CpLink1Proof`]): one 3-pairing multi-Miller loop with one final exponentiation.
pub fn check1_lite<P: MultiMillerLoop<Scalar: FromUniformBytes<64>> + Debug> (
  proof: &CpLink1Proof<P>,
  chat: P::G1,
  bigc: P::G1,
  params: &ParamsKZG<P>,
  z_com: P::G2,
) -> bool {
  let gamma_g2 = params.hiding().expect("CP_link1 needs hiding KZG params").gamma_g2;
  let x = cplink1_challenge::<P>(&chat, &bigc, proof);
  let a = (chat - proof.cprime + (bigc - proof.cprime) * x).to_affine();
  let b = (-(proof.d_small + proof.d * x)).to_affine();
  let neg_pi = (-proof.pi).to_affine();
  let g2 = P::G2Prepared::from(params.g2());
  let z_com = P::G2Prepared::from(z_com.to_affine());
  let gamma_g2 = P::G2Prepared::from(gamma_g2);
  P::multi_miller_loop(&[(&a, &g2), (&b, &z_com), (&neg_pi, &gamma_g2)]).final_exponentiation() == P::Gt::identity()
}

// Helper function for zkFFT: split vector in half
fn split_vector_in_half_zkfft<T: Clone>(vec: Vec<T>) -> (Vec<T>, Vec<T>) {
    let mid = vec.len() / 2;
    (vec[..mid].to_vec(), vec[mid..].to_vec())
}

// Helper function for zkFFT: compute inner product (optimized)
fn inner_product_zkfft(a: &[halo2_proofs::halo2curves::pasta::Fp], b: &[halo2_proofs::halo2curves::pasta::Fp]) -> halo2_proofs::halo2curves::pasta::Fp {
    use ff::Field;
    assert_eq!(a.len(), b.len());
    // Use sum() which is optimized by the compiler
    a.iter().zip(b.iter()).map(|(x, y)| *x * *y).sum()
}

// Helper function for zkFFT: multiexponentiation using halo2's best_multiexp (optimized)
fn multiexp_affine_zkfft(terms: &[(halo2_proofs::halo2curves::pasta::Fp, halo2_proofs::halo2curves::pasta::EqAffine)]) -> halo2_proofs::halo2curves::pasta::EqAffine {
    use halo2_proofs::arithmetic::best_multiexp;
    use halo2_proofs::halo2curves::pasta::EqAffine;

    if terms.is_empty() {
        return EqAffine::identity();
    }

    // Unzip scalars and bases
    let (coeffs, bases): (Vec<_>, Vec<_>) = terms.iter().cloned().unzip();

    // Use halo2's optimized best_multiexp (same as zkFFT repo uses)
    best_multiexp(&coeffs, &bases).into()
}

/// Optimized generator folding for zkFFT (OPTIMIZED VERSION)
///
/// Computes: result[i] = left[i] * scalar_left + right[i] * scalar_right
///
/// **OPTIMIZATION**: Uses parallel batch normalization instead of n separate 2-element MSMs.
/// This is the same optimization applied to bulletproofs fold_points function.
///
/// Performance improvement: ~10-20x faster than the naive approach for large n.
/// - Old: n separate 2-element MSMs (very slow)
/// - New: parallel curve operations + batch normalization (much faster)
fn fold_generators_zkfft(
    left: &[halo2_proofs::halo2curves::pasta::EqAffine],
    right: &[halo2_proofs::halo2curves::pasta::EqAffine],
    scalar_left: halo2_proofs::halo2curves::pasta::Fp,
    scalar_right: halo2_proofs::halo2curves::pasta::Fp,
) -> Vec<halo2_proofs::halo2curves::pasta::EqAffine> {
    use halo2_proofs::arithmetic::parallelize;
    use halo2_proofs::halo2curves::pasta::{EqAffine, Eq};
    use group::Curve;

    assert_eq!(left.len(), right.len(), "Generator halves must have same length");

    let n = left.len();
    let mut result = vec![EqAffine::identity(); n];

    // Parallel computation: each thread handles a chunk of the vectors
    parallelize(&mut result, |result, start| {
        let left = &left[start..start + result.len()];
        let right = &right[start..start + result.len()];

        // Compute projective points: G'[i] = G_L[i] * scalar_left + G_R[i] * scalar_right
        let mut tmp = Vec::with_capacity(result.len());
        for (l, r) in left.iter().zip(right.iter()) {
            tmp.push(l.to_curve() * scalar_left + r.to_curve() * scalar_right);
        }

        // Batch normalize all projective points to affine at once
        // This is much faster than normalizing individually
        Eq::batch_normalize(&tmp, result);
    });

    result
}

/// zkFFT WIP (Witness Indistinguishable Proof) protocol for IPA
///
/// Implements the zkFFT recursive folding protocol from zkFFT/zkFFT/src/prover.rs
/// Proves knowledge of witness vector a satisfying inner product relations with FFT matrices b.
///
/// # Parameters:
/// - `poly`: The witness polynomial (coefficients become witness vector a)
/// - `poly_params`: IPA parameters (provides generators)
/// - `domain`: Evaluation domain (provides omega for FFT matrices)
/// - `alpha`: Blinding factor for the initial commitment
///
/// # Returns:
/// Tuple of (proof_bytes, prover_time, verifier_time, proof_size)
pub fn zkfft_commit_ipa(
    poly: Polynomial<halo2_proofs::halo2curves::pasta::Fp, Coeff>,
    poly_params: &ParamsIPA<EqAffine>,
    domain: EvaluationDomain<halo2_proofs::halo2curves::pasta::Fp>,
    alpha: halo2_proofs::halo2curves::pasta::Fp,
) -> (Vec<u8>, Duration, Duration, usize) {

    use halo2_proofs::halo2curves::pasta::{Fp, EqAffine, Eq};
    use halo2_proofs::poly::commitment::Params;
    use halo2_proofs::transcript::{Blake2bWrite, Challenge255, TranscriptWrite, TranscriptWriterBuffer};
    use ff::Field;
    use group::Curve;

    let zkfft_timer = Instant::now();

    // Initialize Blake2b transcript for Fiat-Shamir
    let mut transcript = Blake2bWrite::<Vec<u8>, EqAffine, Challenge255<EqAffine>>::init(vec![]);

    // Step 2: Extract witness vector a from polynomial coefficients
    let mut a: Vec<Fp> = poly.values.clone();
    let n = a.len();

    // Ensure n is power of 2
    let next_pow2 = n.next_power_of_two();
    if n < next_pow2 {
        a.resize(next_pow2, Fp::ZERO);
    }

    let n = a.len();
    let k = n; // Same size as witness

    println!("zkFFT: n={}, k={}", n, k);

    // Step 3: Build FFT matrices (b vectors) - LAZY REPRESENTATION
    let omega = domain.get_omega();

    // Use lazy representation to avoid materializing 32GB matrix
    // Memory: ~2MB (2*n*32 bytes) vs ~32GB (n²*32 bytes) for n=32,768
    let mut b_lazy = LazyBMatrix::new(omega, n);

    // Step 4: Extract generators from IPA params
    let generators_g: Vec<EqAffine> = poly_params.get_g()
        .iter()
        .take(n)
        .copied()
        .collect();

    // Use the SAME generators as generators_g (since SRS might be too small)
    let generator_g: Vec<EqAffine> = generators_g.clone();

    // For generator_h (blinding generator) - use w instead of g[n]
    let generator_h: EqAffine = poly_params.get_w();

    // Use alpha parameter (will be updated during folding)
    let mut alpha = alpha;

    // Step 5: Implement zkFFT recursive folding
    let mut g_bold = generators_g.clone();

    // Recursive folding loop
    while g_bold.len() > 1 {
        // Split vectors in half
        let (a1, a2) = split_vector_in_half_zkfft(a.clone());
        let half_size = a1.len(); // Size of each half
        let (g_bold1, g_bold2) = split_vector_in_half_zkfft(g_bold.clone());

        // Random blinding factors for this round
        let d_l = Fp::random(OsRng);
        let d_r = Fp::random(OsRng);

        // Compute cross inner products using lazy representation
        let mut c_l: Vec<Fp> = vec![];
        let mut c_r: Vec<Fp> = vec![];

        // c_l[i] = <a1, b2[i]> where b2[i] is second half of row i (offset = half_size)
        for i in 0..k {
            let ip = b_lazy.inner_product_with_offset(&a1, i, half_size);
            c_l.push(ip);
        }

        // c_r[i] = <a2, b1[i]> where b1[i] is first half of row i (no offset)
        for i in 0..k {
            let ip = b_lazy.inner_product_with(&a2, i);
            c_r.push(ip);
        }

        // Create L commitment
        let mut L_terms: Vec<(Fp, EqAffine)> = a1.iter()
            .copied()
            .zip(g_bold2.iter().copied())
            .chain(c_l.iter().copied().zip(generator_g.iter().copied()))
            .collect();
        L_terms.push((d_l, generator_h));
        let L = multiexp_affine_zkfft(&L_terms);

        // Create R commitment
        let mut R_terms: Vec<(Fp, EqAffine)> = a2.iter()
            .copied()
            .zip(g_bold1.iter().copied())
            .chain(c_r.iter().copied().zip(generator_g.iter().copied()))
            .collect();
        R_terms.push((d_r, generator_h));
        let R = multiexp_affine_zkfft(&R_terms);

        // Write L and R to transcript
        transcript.write_point(L).unwrap();
        transcript.write_point(R).unwrap();

        // Get challenge from transcript (Fiat-Shamir transform)
        let e = *transcript.squeeze_challenge_scalar::<()>();
        let inv_e = e.invert().unwrap();
        let e_square = e.square();
        let inv_e_square = inv_e.square();

        // Fold vectors
        a = a1.iter().zip(a2.iter())
            .map(|(&x1, &x2)| x1 * e + x2 * inv_e)
            .collect();

        // Fold lazy b matrix (O(n) update instead of O(n²) materialization!)
        b_lazy.fold(inv_e, e);

        // Fold generators (OPTIMIZED: parallel batch normalization)
        g_bold = fold_generators_zkfft(&g_bold1, &g_bold2, inv_e, e);

        // Update alpha
        alpha += d_l * e_square + d_r * inv_e_square;
    }

    // Final commitment (when vectors reduced to size 1)
    let r = Fp::random(OsRng);
    let delta = Fp::random(OsRng);

    let mut g_terms = vec![];
    for (i, g_i) in generator_g.iter().enumerate() {
        // After all folding, b[i][0] = row_start[i]
        g_terms.push((r * b_lazy.row_start[i], *g_i));
    }

    let mut A_terms = vec![(r, g_bold[0]), (delta, generator_h)];
    A_terms.extend(g_terms);
    let A = multiexp_affine_zkfft(&A_terms);

    // Write final A commitment to transcript
    transcript.write_point(A).unwrap();

    // Get final challenge from transcript
    let e_final = *transcript.squeeze_challenge_scalar::<()>();

    // Compute final answers
    let r_answer = r + (a[0] * e_final);
    let delta_answer = delta + (alpha * e_final);

    // Write answers to transcript
    transcript.write_scalar(r_answer).unwrap();
    transcript.write_scalar(delta_answer).unwrap();

    // Finalize transcript to get proof bytes
    let proof_bytes = transcript.finalize();
    let proof_size = proof_bytes.len();

    let prover_time = zkfft_timer.elapsed();
    println!("zkFFT-IPA: Prover time: {:?}", prover_time);
    println!("zkFFT-IPA: Proof size: {} bytes", proof_size);

    // Placeholder verifier time (will be updated after verifier runs)
    let verifier_time = Duration::from_micros(0);

    (proof_bytes, prover_time, verifier_time, proof_size)
}

/// zkFFT WIP (Witness Indistinguishable Proof) protocol for IPA - FFT OPTIMIZED VERSION
///
/// Same as zkfft_commit_ipa but uses FFT for computing inner products:
/// - O(n log n) per iteration instead of O(n²)
/// - Total: O(n log² n) instead of O(n² log n)
///
/// # Parameters:
/// - `poly`: The witness polynomial (coefficients become witness vector a)
/// - `poly_params`: IPA parameters (provides generators)
/// - `domain`: Evaluation domain (provides omega for FFT matrices)
/// - `alpha`: Blinding factor for the initial commitment
///
/// # Returns:
/// Tuple of (proof_bytes, prover_time, verifier_time, proof_size)
pub fn zkfft_commit_ipa_fft(
    poly: Polynomial<halo2_proofs::halo2curves::pasta::Fp, Coeff>,
    poly_params: &ParamsIPA<EqAffine>,
    domain: EvaluationDomain<halo2_proofs::halo2curves::pasta::Fp>,
    alpha: halo2_proofs::halo2curves::pasta::Fp,
) -> (Vec<u8>, Duration, Duration, usize) {

    use halo2_proofs::halo2curves::pasta::{Fp, EqAffine, Eq};
    use halo2_proofs::poly::commitment::Params;
    use halo2_proofs::transcript::{Blake2bWrite, Challenge255, TranscriptWrite, TranscriptWriterBuffer};
    use ff::Field;
    use group::Curve;

    let zkfft_timer = Instant::now();

    // Initialize Blake2b transcript for Fiat-Shamir
    let mut transcript = Blake2bWrite::<Vec<u8>, EqAffine, Challenge255<EqAffine>>::init(vec![]);

    // Step 2: Extract witness vector a from polynomial coefficients
    let mut a: Vec<Fp> = poly.values.clone();
    let n = a.len();

    // Ensure n is power of 2
    let next_pow2 = n.next_power_of_two();
    if n < next_pow2 {
        a.resize(next_pow2, Fp::ZERO);
    }

    let n = a.len();
    let k = n; // Same size as witness

    println!("zkFFT-FFT: n={}, k={}", n, k);

    // Step 3: Build FFT matrices (b vectors) - LAZY REPRESENTATION
    let omega = domain.get_omega();

    // Use lazy representation to avoid materializing 32GB matrix
    let mut b_lazy = LazyBMatrix::new(omega, n);

    // Step 4: Extract generators from IPA params
    let generators_g: Vec<EqAffine> = poly_params.get_g()
        .iter()
        .take(n)
        .copied()
        .collect();

    let generator_g: Vec<EqAffine> = generators_g.clone();
    let generator_h: EqAffine = poly_params.get_w();

    let mut alpha = alpha;

    // Step 5: Implement zkFFT recursive folding with FFT optimization
    let mut g_bold = generators_g.clone();

    // Recursive folding loop
    while g_bold.len() > 1 {
        // Split vectors in half
        let (a1, a2) = split_vector_in_half_zkfft(a.clone());
        let half_size = a1.len();
        let (g_bold1, g_bold2) = split_vector_in_half_zkfft(g_bold.clone());

        // Random blinding factors for this round
        let d_l = Fp::random(OsRng);
        let d_r = Fp::random(OsRng);

        // ==================== FFT OPTIMIZATION ====================
        // Instead of O(k * half_size) = O(n²/2) per iteration,
        // we use FFT for O(half_size * log(half_size)) = O(n/2 * log(n/2))

        // c_l[i] = <a1, b2[i]> where b2[i] is second half of row i (offset = half_size)
        // = row_start[i] * omega^(i*half_size) * DFT(a1)[i]
        let c_l = b_lazy.compute_all_inner_products_with_offset_fft(&a1, half_size);

        // c_r[i] = <a2, b1[i]> where b1[i] is first half of row i (no offset)
        // = row_start[i] * DFT(a2)[i]
        let c_r = b_lazy.compute_all_inner_products_fft(&a2);
        // ==========================================================

        // Create L commitment
        let mut L_terms: Vec<(Fp, EqAffine)> = a1.iter()
            .copied()
            .zip(g_bold2.iter().copied())
            .chain(c_l.iter().copied().zip(generator_g.iter().copied()))
            .collect();
        L_terms.push((d_l, generator_h));
        let L = multiexp_affine_zkfft(&L_terms);

        // Create R commitment
        let mut R_terms: Vec<(Fp, EqAffine)> = a2.iter()
            .copied()
            .zip(g_bold1.iter().copied())
            .chain(c_r.iter().copied().zip(generator_g.iter().copied()))
            .collect();
        R_terms.push((d_r, generator_h));
        let R = multiexp_affine_zkfft(&R_terms);

        // Write L and R to transcript
        transcript.write_point(L).unwrap();
        transcript.write_point(R).unwrap();

        // Get challenge from transcript (Fiat-Shamir transform)
        let e = *transcript.squeeze_challenge_scalar::<()>();
        let inv_e = e.invert().unwrap();
        let e_square = e.square();
        let inv_e_square = inv_e.square();

        // Fold vectors
        a = a1.iter().zip(a2.iter())
            .map(|(&x1, &x2)| x1 * e + x2 * inv_e)
            .collect();

        // Fold lazy b matrix (O(n) update)
        b_lazy.fold(inv_e, e);

        // Fold generators (OPTIMIZED: parallel batch normalization)
        g_bold = fold_generators_zkfft(&g_bold1, &g_bold2, inv_e, e);

        // Update alpha
        alpha += d_l * e_square + d_r * inv_e_square;
    }

    // Final commitment (when vectors reduced to size 1)
    let r = Fp::random(OsRng);
    let delta = Fp::random(OsRng);

    let mut g_terms = vec![];
    for (i, g_i) in generator_g.iter().enumerate() {
        g_terms.push((r * b_lazy.row_start[i], *g_i));
    }

    let mut A_terms = vec![(r, g_bold[0]), (delta, generator_h)];
    A_terms.extend(g_terms);
    let A = multiexp_affine_zkfft(&A_terms);

    // Write final A commitment to transcript
    transcript.write_point(A).unwrap();

    // Get final challenge from transcript
    let e_final = *transcript.squeeze_challenge_scalar::<()>();

    // Compute final answers
    let r_answer = r + (a[0] * e_final);
    let delta_answer = delta + (alpha * e_final);

    // Write answers to transcript
    transcript.write_scalar(r_answer).unwrap();
    transcript.write_scalar(delta_answer).unwrap();

    // Finalize transcript to get proof bytes
    let proof_bytes = transcript.finalize();
    let proof_size = proof_bytes.len();

    let prover_time = zkfft_timer.elapsed();
    println!("zkFFT-FFT: Prover time: {:?}", prover_time);
    println!("zkFFT-FFT: Proof size: {} bytes", proof_size);

    let verifier_time = Duration::from_micros(0);

    (proof_bytes, prover_time, verifier_time, proof_size)
}

/// zkFFT Verifier for IPA
///
/// Verifies the zkFFT proof by:
/// 1. Reading L/R commitments from transcript and folding witness matrices
/// 2. Reading final A commitment and challenge
/// 3. Reading answer scalars
/// 4. Checking the verification equation: -e*P + e²*L₁ + e⁻²*R₁ + ... + r*g + r*b[i][0]*g'[i] + δ*h - A = 0
///
/// # Parameters:
/// - `proof_bytes`: The proof from the prover
/// - `b`: FFT witness matrices (same as prover)
/// - `generators_g`: Generator vector for witness commitments
/// - `generator_g`: Generator vector for inner product commitments
/// - `generator_h`: Blinding generator
/// - `commitment_P`: Initial commitment to witness
///
/// # Returns:
/// `true` if verification passes, `false` otherwise
pub fn zkfft_verify_ipa(
    proof_bytes: &[u8],
    b_lazy: LazyBMatrix,
    generators_g: Vec<halo2_proofs::halo2curves::pasta::EqAffine>,
    generator_g: Vec<halo2_proofs::halo2curves::pasta::EqAffine>,
    generator_h: halo2_proofs::halo2curves::pasta::EqAffine,
    commitment_P: halo2_proofs::halo2curves::pasta::EqAffine,
) -> bool {
    use halo2_proofs::halo2curves::pasta::{Fp, EqAffine};
    use halo2_proofs::transcript::{Blake2bRead, Challenge255, TranscriptRead, TranscriptReadBuffer};
    use ff::Field;

    let n = generators_g.len();
    let m = n.trailing_zeros() as usize; // number of folding rounds

    // Initialize transcript for reading
    let mut transcript = Blake2bRead::<&[u8], EqAffine, Challenge255<EqAffine>>::init(proof_bytes);

    // Phase 1: Read proof and collect challenges (NO EC ops — just transcript parsing)
    let mut challenges = Vec::with_capacity(m);
    let mut inv_challenges = Vec::with_capacity(m);
    let mut L_points = Vec::with_capacity(m);
    let mut R_points = Vec::with_capacity(m);

    for _ in 0..m {
        let L = transcript.read_point().unwrap();
        let R = transcript.read_point().unwrap();
        let e = *transcript.squeeze_challenge_scalar::<()>();
        let inv_e = e.invert().unwrap();

        L_points.push(L);
        R_points.push(R);
        challenges.push(e);
        inv_challenges.push(inv_e);
    }

    let A = transcript.read_point().unwrap();
    let e_final = *transcript.squeeze_challenge_scalar::<()>();
    let r_answer = transcript.read_scalar().unwrap();
    let delta_answer = transcript.read_scalar().unwrap();

    // Phase 2: Compute generator folding scalars s_j in O(n) field muls via butterfly.
    // After all folds, g_final = sum_j s_j * g_j where:
    //   s_j = product over bits of j: bit k=0 -> inv_e[k], bit k=1 -> e[k]
    let mut s = vec![Fp::ONE];
    for round in 0..m {
        let mut new_s = Vec::with_capacity(s.len() * 2);
        for &v in &s {
            new_s.push(v * inv_challenges[round]);
            new_s.push(v * challenges[round]);
        }
        s = new_s;
    }

    // Phase 3: Compute final b_lazy row_start[i] directly from challenges.
    // After all folds: row_start[i] = product_{k=0}^{m-1} (inv_e[k] + omega^(i*half_size_k) * e[k])
    // Use iterative powers of omega^half_size to avoid expensive .pow() calls.
    let k = b_lazy.omega_base.len();
    let mut final_row_start = vec![Fp::ONE; k];
    let mut half_size = n / 2;
    for round in 0..m {
        // omega^half_size for this round; compute powers iteratively: O(k) muls
        let omega_half = b_lazy.omega_base[1].pow([half_size as u64]);
        let mut omega_i_half = Fp::ONE; // omega^(0 * half_size)
        for i in 0..k {
            final_row_start[i] *= inv_challenges[round] + omega_i_half * challenges[round];
            omega_i_half *= omega_half;
        }
        half_size /= 2;
    }

    // Phase 4: Single multiexp combining everything.
    // Verification equation: -e_final*(P + e²L₁ + e⁻²R₁ + ...) + r*sum(s_j*g_j) + r*sum(row_start[i]*g'[i]) + δ*h - A = 0
    let mut multiexp_terms: Vec<(Fp, EqAffine)> = Vec::with_capacity(2 * n + 2 * m + 3);

    // -e_final * P
    multiexp_terms.push((-e_final, commitment_P));

    // -e_final * e_k² * L_k  and  -e_final * inv_e_k² * R_k
    for round in 0..m {
        multiexp_terms.push((-e_final * challenges[round].square(), L_points[round]));
        multiexp_terms.push((-e_final * inv_challenges[round].square(), R_points[round]));
    }

    // r * s_j * g_j (deferred generator folding — replaces O(n) EC additions)
    for j in 0..n {
        multiexp_terms.push((r_answer * s[j], generators_g[j]));
    }

    // r * final_row_start[i] * g'[i]
    for i in 0..k {
        multiexp_terms.push((r_answer * final_row_start[i], generator_g[i]));
    }

    // delta * h
    multiexp_terms.push((delta_answer, generator_h));

    // -A
    multiexp_terms.push((-Fp::ONE, A));

    let result = multiexp_affine_zkfft(&multiexp_terms);
    result == EqAffine::identity()
}

fn fast_product_parallel<F: WithSmallOrderMulGroup<3>>(polys: &[Polynomial<F, Coeff>]) -> Polynomial<F, Coeff> {
  if polys.is_empty() {
      return Polynomial::from_coefficients_vec(vec![F::ONE]);
  }

  // Group polynomials into chunks and compute products within each chunk
  let chunk_size = (polys.len() as f64).sqrt() as usize + 1;
  let chunk_products: Vec<_> = polys
      .par_chunks(chunk_size)
      .map(|chunk| chunk.iter().fold(Polynomial::from_coefficients_vec(vec![F::ONE]), |a, b| a * b))
      .collect();

  // Combine chunk products
  chunk_products.into_par_iter().reduce(
      || Polynomial::from_coefficients_vec(vec![F::ONE]),
      |a, b| a * &b
  )
}

pub fn powers<F: Field>(base: F) -> impl Iterator<Item = F> {
  std::iter::successors(Some(F::ONE), move |power| Some(base * power))
}

pub fn vanishing_on_set<F: Field + WithSmallOrderMulGroup<3>>(set: &[F]) -> Polynomial<F, Coeff> {
  let mut vanishing = Polynomial::<F, Coeff>{
      values: vec![F::ONE],
      _marker: PhantomData,
  };

  let mut iter = 0;
  let mut polys = vec![];
  for point in set {
      vanishing = vanishing.naive_mul(&Polynomial::<F, Coeff>{
          values: vec![-*point, F::ONE],
          _marker: PhantomData,
      });
      if iter % 1000 == 0 {
          polys.push(vanishing);
          vanishing = Polynomial::<F, Coeff>::from_coefficients_vec(vec![F::ONE]);
      }
      iter += 1;
  }
  polys.push(vanishing);
  //vanishing = polys.iter().fold(Polynomial::<F, Coeff>::from_coefficients_vec(vec![F::ONE]), |a, b| a * b);
  vanishing = fast_product_parallel(&polys);
  vanishing
}
// Get the public values
pub fn get_public_values<F: PrimeField>() -> Vec<F> {
  let mut public_vals = vec![];
  for val in PUBLIC_VALS.lock().unwrap().iter() {
    let val = F::from_str_vartime(&val.to_str_radix(10));
    public_vals.push(val.unwrap());
  }
  public_vals
}

// Broadcast
fn shape_dominates(s1: &[usize], s2: &[usize]) -> bool {
  if s1.len() != s2.len() {
    return false;
  }

  for (x1, x2) in s1.iter().zip(s2.iter()) {
    if x1 < x2 {
      return false;
    }
  }

  true
}

// Precondition: s1.len() < s2.len()
fn intermediate_shape(s1: &[usize], s2: &[usize]) -> Vec<usize> {
  let mut res = vec![1; s2.len() - s1.len()];
  for s in s1.iter() {
    res.push(*s);
  }
  res
}

fn final_shape(s1: &[usize], s2: &[usize]) -> Vec<usize> {
  let mut res = vec![];
  for (x1, x2) in s1.iter().zip(s2.iter()) {
    res.push(std::cmp::max(*x1, *x2));
  }
  res
}

pub fn broadcast<G: Clone>(
  x1: &Array<G, IxDyn>,
  x2: &Array<G, IxDyn>,
) -> (Array<G, IxDyn>, Array<G, IxDyn>) {
  if x1.shape() == x2.shape() {
    return (x1.clone(), x2.clone());
  }

  if x1.ndim() == x2.ndim() {
    let s1 = x1.shape();
    let s2 = x2.shape();
    if shape_dominates(s1, s2) {
      return (x1.clone(), x2.broadcast(s1).unwrap().into_owned());
    } else if shape_dominates(x2.shape(), x1.shape()) {
      return (x1.broadcast(s2).unwrap().into_owned(), x2.clone());
    }
  }

  let (tmp1, tmp2) = if x1.ndim() < x2.ndim() {
    (x1, x2)
  } else {
    (x2, x1)
  };

  // tmp1.ndim() < tmp2.ndim()
  let s1 = tmp1.shape();
  let s2 = tmp2.shape();
  let s = intermediate_shape(s1, s2);
  let final_shape = final_shape(s2, s.as_slice());

  let tmp1 = tmp1.broadcast(s.clone()).unwrap().into_owned();
  let tmp1 = tmp1.broadcast(final_shape.as_slice()).unwrap().into_owned();
  let tmp2 = tmp2.broadcast(final_shape.as_slice()).unwrap().into_owned();
  // println!("x1: {:?} x2: {:?}", x1.shape(), x2.shape());
  // println!("s1: {:?} s2: {:?} s: {:?}", s1, s2, s);
  // println!("tmp1 shape: {:?}", tmp1.shape());
  // println!("tmp2 shape: {:?}", tmp2.shape());

  if x1.ndim() < x2.ndim() {
    return (tmp1, tmp2);
  } else {
    return (tmp2, tmp1);
  }
}

/// Multiplies a polynomial by a scalar.
fn poly_scalar_mul<F: Field>(a: F, p: &Polynomial<F, Coeff>) -> Polynomial<F, Coeff> {
  p.clone() * a
}

/// Adds two polynomials.
fn poly_add<F: Field>(u: &Polynomial<F, Coeff>, v: &Polynomial<F, Coeff>) -> Polynomial<F, Coeff> {
  u.clone() + v
}

/// Subtracts polynomial v from polynomial u.
fn poly_sub<F: Field>(u: &Polynomial<F, Coeff>, v: &Polynomial<F, Coeff>) -> Polynomial<F, Coeff> {
  u.clone() - v
}

/// Multiplies two polynomials using FFT.
fn poly_mul<F: Field + WithSmallOrderMulGroup<3>>(u: &Polynomial<F, Coeff>, v: &Polynomial<F, Coeff>) -> Polynomial<F, Coeff> {
  u.clone() * v
}

fn poly_deg<F: Field>(p: &Polynomial<F, Coeff>) -> usize {
  let norm = p.normalize();
  norm.values.len() - 1
}

/// Scales a polynomial by multiplying/dividing by x^n.
fn poly_scale<F: Field>(p: &Polynomial<F, Coeff>, n: isize) -> Polynomial<F, Coeff> {
  if n >= 0 {
      let mut coeffs = vec![F::ZERO; n as usize];
      coeffs.extend(p.values.clone());
      Polynomial::from_coefficients_vec(coeffs)
  } else {
      let n_abs = n.abs() as usize;
      Polynomial::from_coefficients_vec(p.values.iter().skip(n_abs).cloned().collect())
  }
}

fn poly_recip<F: Field + WithSmallOrderMulGroup<3>>(p: &Polynomial<F, Coeff>) -> Polynomial<F, Coeff> {
  let k = poly_deg(p) + 1;
  assert!(k > 0 && !(*p.values.last().unwrap() == F::ZERO) && (k & (k - 1)) == 0, "k must be a power of 2: {}", k);

  if k == 1 {
      return Polynomial::from_coefficients_vec(vec![p.values[0].invert().unwrap()]);
  }

  let q = poly_recip(&Polynomial::from_coefficients_vec(p.values[k/2..].to_vec()));
  let r = poly_sub(
      &poly_scale(&poly_scalar_mul(F::ONE + F::ONE, &q), 3 * k as isize / 2 - 2),
      &poly_mul(&poly_mul(&q, &q), p),
  );

  poly_scale(&r, -(k as isize) + 2)
}
/// Fast polynomial division u(x) / v(x).
pub fn poly_divmod<F: Field + WithSmallOrderMulGroup<3>>(u: &Polynomial<F, Coeff>, v: &Polynomial<F, Coeff>) -> (Polynomial<F, Coeff>, Polynomial<F, Coeff>) {

  let m = poly_deg(u);
  let n = poly_deg(v);
  if m < n {
    return (Polynomial::zero(), u.clone())
  }
  // Ensure deg(v) is one less than some power of 2
  let nd = (n + 1).next_power_of_two() - 1 - n;
  let ue = poly_scale(u, nd as isize);
  let ve = poly_scale(v, nd as isize);

  let s = poly_recip(&ve);
  let q = poly_scale(&poly_mul(&ue, &s), -2 * poly_deg(&ve) as isize);

  // Handle case when m > 2n
  let q = if m > 2 * n {
      let t = poly_sub(&poly_scale(&Polynomial::from_coefficients_vec(vec![F::ONE]), 2 * poly_deg(&ve) as isize), &poly_mul(&s, &ve));
      let (q2, _) = poly_divmod(&poly_scale(&poly_mul(&ue, &t), -2 * poly_deg(&ve) as isize), &ve);
      poly_add(&q, &q2)
  } else {
      q
  };

  // Remainder, r = u - v * q
  let r = poly_sub(u, &poly_mul(v, &q));

  (q, r)
}

/// Division with remainder by the vanishing polynomial Z of a subset S of the evaluation domain H (|H| = n = 2^k),
/// i.e. any monic divisor with Z | X^n - 1 (Lunar's Z_i on a block W_i of H, Apollo's Z on the weight rows).
/// Costs six size-n FFTs for a division with remainder and two for an exact division, independent of deg Z;
/// the generic `poly_divmod` above costs about (n / deg Z) size-2n FFT multiplications on the same inputs.
///
/// Everything that depends only on the divisor is computed once here (setup): the complementary factor
/// w = (X^n - 1) / Z evaluated on H (zero outside S), and 1/Z and 1/w evaluated on the coset zeta*H, where
/// neither vanishes.
///
/// Write u = q*Z + r with deg r < deg Z = d. Then u*w = q*(X^n - 1) + r*w with deg(r*w) < d + (n - d) = n, so
/// r*w is u*w reduced mod X^n - 1: the cyclic convolution of u and w on H, i.e. the pointwise product of their
/// evaluations on H. r = (r*w)/w and q = (u - r)/Z are then exact divisions, done pointwise on the coset.
pub struct VanishingDivisor<F: WithSmallOrderMulGroup<3>> {
  pub z: Polynomial<F, Coeff>,
  pub degree: usize,
  domain: EvaluationDomain<F>,
  w_evals: Vec<F>,
  z_coset_inv: Vec<F>,
  w_coset_inv: Vec<F>,
}

impl<F: WithSmallOrderMulGroup<3>> VanishingDivisor<F> {
  pub fn new(k: u32, z: &Polynomial<F, Coeff>) -> Self {
    use ff::BatchInvert;
    let n = 1usize << k;
    let z = z.normalize();
    let degree = z.values.len() - 1;
    assert!(degree >= 1 && degree < n, "divisor degree {} must be in [1, 2^k)", degree);
    assert!(z.values[degree] == F::ONE, "divisor must be monic");
    // j = 2: the "extended" domain is then the coset zeta*H of size n itself (with j = 1 the fork's
    // extended_to_coeff truncates to 0 coefficients).
    let domain = EvaluationDomain::<F>::new(2, k);
    assert_eq!(domain.extended_len(), n);

    let mut z_pad = z.values.clone();
    z_pad.resize(n, F::ZERO);
    let z_coset = domain.coeff_to_extended(Polynomial::from_coefficients_vec(z_pad)).values;
    assert!(z_coset.iter().all(|v| !v.is_zero_vartime()), "divisor vanishes on the coset: it does not divide X^n - 1");
    let mut z_coset_inv = z_coset.clone();
    z_coset_inv.iter_mut().batch_invert();
    // X^n - 1 is the constant zeta^n - 1 on the coset.
    let t = F::ZETA.pow_vartime([n as u64]) - F::ONE;
    let t_inv = t.invert().unwrap();
    let w_coset: Vec<F> = z_coset_inv.iter().map(|zi| *zi * t).collect();
    let w_coset_inv: Vec<F> = z_coset.iter().map(|zc| *zc * t_inv).collect();
    let w_coeffs = domain.extended_to_coeff(Polynomial { values: w_coset, _marker: PhantomData });
    let w_evals = domain.coeff_to_lagrange(Polynomial::from_coefficients_vec(w_coeffs)).values;
    Self { z, degree, domain, w_evals, z_coset_inv, w_coset_inv }
  }

  pub fn n(&self) -> usize {
    self.w_evals.len()
  }

  fn padded(&self, u: &Polynomial<F, Coeff>) -> Polynomial<F, Coeff> {
    let n = self.n();
    assert!(u.values.len() <= n, "dividend has {} coefficients, the domain has {}", u.values.len(), n);
    let mut v = u.values.clone();
    v.resize(n, F::ZERO);
    Polynomial::from_coefficients_vec(v)
  }

  /// (q, r) with u = q*Z + r and deg r < deg Z; requires deg u < n.
  pub fn divmod(&self, u: &Polynomial<F, Coeff>) -> (Polynomial<F, Coeff>, Polynomial<F, Coeff>) {
    let n = self.n();
    let d = self.degree;
    let u = u.normalize();
    if u.values.len() <= d {
      return (Polynomial::zero(), u);
    }
    let u_pad = self.padded(&u);
    // r*w = (u*w) mod (X^n - 1): pointwise product of the evaluations on H.
    let mut rw = self.domain.coeff_to_lagrange(u_pad.clone());
    rw.values.iter_mut().zip(self.w_evals.iter()).for_each(|(a, w)| *a *= w);
    let rw = self.domain.lagrange_to_coeff(rw);
    // r = (r*w) / w, exact, on the coset.
    let mut r_coset = self.domain.coeff_to_extended(rw);
    r_coset.values.iter_mut().zip(self.w_coset_inv.iter()).for_each(|(a, w)| *a *= w);
    // q = (u - r) / Z, exact, on the coset.
    let mut q_coset = self.domain.coeff_to_extended(u_pad);
    q_coset.values.iter_mut().zip(r_coset.values.iter()).zip(self.z_coset_inv.iter())
      .for_each(|((a, r), z)| *a = (*a - r) * z);
    let mut r = self.domain.extended_to_coeff(r_coset);
    debug_assert!(r[d..].iter().all(|c| c.is_zero_vartime()), "remainder has degree >= deg Z");
    r.truncate(d);
    let mut q = self.domain.extended_to_coeff(q_coset);
    q.truncate(n - d);
    (Polynomial::from_coefficients_vec(q).normalize(), Polynomial::from_coefficients_vec(r).normalize())
  }

  /// u / Z for u divisible by Z (deg u < n); two FFTs. Exactness is only checked in debug builds.
  pub fn div_exact(&self, u: &Polynomial<F, Coeff>) -> Polynomial<F, Coeff> {
    let n = self.n();
    let u_pad = self.padded(u);
    let mut q_coset = self.domain.coeff_to_extended(u_pad);
    q_coset.values.iter_mut().zip(self.z_coset_inv.iter()).for_each(|(a, z)| *a *= z);
    let mut q = self.domain.extended_to_coeff(q_coset);
    q.truncate(n - self.degree);
    let q = Polynomial::from_coefficients_vec(q).normalize();
    debug_assert!(self.divmod(u).1.is_zero(), "division is not exact");
    q
  }
}

#[cfg(test)]
mod vanishing_divisor_tests {
  use super::*;
  use halo2curves::bn256::Fr;
  use rand_core::OsRng;

  fn random_poly(len: usize) -> Polynomial<Fr, Coeff> {
    Polynomial::from_coefficients_vec((0..len).map(|_| Fr::random(OsRng)).collect())
  }

  fn check(k: u32, start: usize, d: usize, u_len: usize) {
    let n = 1usize << k;
    let hh = EvaluationDomain::<Fr>::new(1, k);
    let hh_vals: Vec<Fr> = powers(hh.get_omega()).take(n).collect();
    let z = vanishing_on_set(&hh_vals[start..start + d]);
    let zdiv = VanishingDivisor::new(k, &z);
    let u = random_poly(u_len);
    let (q, r) = zdiv.divmod(&u);
    let (q_ref, r_ref) = poly_divmod(&u, &z);
    assert_eq!(q.normalize().values, q_ref.normalize().values, "quotient mismatch (k={}, d={}, u_len={})", k, d, u_len);
    assert_eq!(r.normalize().values, r_ref.normalize().values, "remainder mismatch (k={}, d={}, u_len={})", k, d, u_len);
    assert!(r.values.len() <= d);
    let back = q.naive_mul(&z) + &r;
    assert_eq!(back.normalize().values, u.normalize().values);
    // Exact division of q*Z.
    let qz = q.naive_mul(&z);
    assert_eq!(zdiv.div_exact(&qz).normalize().values, q.normalize().values);
  }

  #[test]
  fn divmod_matches_generic_division() {
    check(8, 0, 37, 256);        // Lunar: prefix block, full-degree dividend
    check(8, 3 * 37, 37, 256);   // a later block
    check(8, 0, 1, 256);         // single root
    check(8, 0, 255, 256);       // d = n - 1
    check(8, 0, 37, 200);        // deg u < n - 1
    check(8, 0, 37, 20);         // deg u < d: trivial
    check(10, 5, 100, 1024);
  }
}

#[cfg(test)]
mod cplink1_hiding_tests {
  //! CP_link_1 on hiding KZG: honest proofs verify; another pi, a wrong blind of the advice commitment, or an
  //! advice column that differs from the weights on a row where Z vanishes is rejected.
  //!   cargo test --release --lib cplink1_hiding
  use super::*;
  use halo2_proofs::poly::kzg::commitment::HidingKZG;
  use halo2curves::bn256::{Bn256, Fr, G1};

  fn run(tamper: &str) -> bool {
    let (k, d) = (6u32, 20usize);
    let n = 1usize << k;
    let mut params = ParamsKZG::<Bn256>::setup(k, OsRng);
    params.set_hiding(HidingKZG::setup(OsRng));
    let hh = EvaluationDomain::<Fr>::new(1, k);
    let hh_vals: Vec<Fr> = powers(hh.get_omega()).take(n).collect();
    let z = vanishing_on_set(&hh_vals[..d]);
    let zdiv = VanishingDivisor::new(k, &z);
    let (z_g1, z_g2) = (params.commit_g1(&z), params.commit_g2(&z));
    // The weights sit in the first d rows of the advice column; its other rows hold anything.
    let weights: Vec<Fr> = (0..d).map(|_| Fr::random(OsRng)).collect();
    let mut col: Vec<Fr> = (0..n).map(|_| Fr::random(OsRng)).collect();
    col[..d].copy_from_slice(&weights);
    if tamper == "column" {
      col[d / 2] += Fr::ONE;
    }
    // u: the weights as a polynomial on H that is not reduced mod Z (as Lunar's u'_j), so q_small != 0.
    let mut u_vals: Vec<Fr> = (0..n).map(|_| Fr::random(OsRng)).collect();
    u_vals[..d].copy_from_slice(&weights);
    let u = hh.lagrange_to_coeff(hh.lagrange_from_vec(u_vals));
    let a = hh.lagrange_to_coeff(hh.lagrange_from_vec(col));
    let (r_u, r_a) = (Fr::random(OsRng), Fr::random(OsRng));
    let (chat, bigc) = (params.commit(&u, Blind(r_u)), params.commit(&a, Blind(r_a)));
    let r_a_prover = if tamper == "blind" { r_a + Fr::ONE } else { r_a };
    let (mut proof, _) = cplink1_lite(&u, &chat, r_u, &bigc, r_a_prover, &zdiv, &z_g1, &a, &params);
    if tamper == "pi" {
      proof.pi += G1::generator();
    }
    check1_lite(&proof, chat, bigc, &params, z_g2)
  }

  #[test]
  fn honest() {
    assert!(run(""));
  }

  #[test]
  fn other_pi() {
    assert!(!run("pi"));
  }

  #[test]
  fn wrong_blind() {
    assert!(!run("blind"));
  }

  #[test]
  fn column_differs() {
    // The exact division asserts in debug builds; in release the quotient is wrong and the check fails.
    if cfg!(debug_assertions) {
      return;
    }
    assert!(!run("column"));
  }
}

#[cfg(test)]
mod multiexp_tests {
    use halo2_proofs::arithmetic::{best_multiexp, multiexp_batch_affine, multiexp_chunked};
    use ff::Field;
    use group::{prime::PrimeCurveAffine, Curve, Group};
    use halo2_proofs::halo2curves::bn256::{Fr, G1Affine, G1};
    use rand_core::OsRng;

    #[test]
    fn batch_affine_matches_chunked() {
        let max_k = 14;
        let n = 1 << max_k;
        let points: Vec<G1> = (0..n).map(|_| G1::random(OsRng)).collect();
        let mut bases = vec![G1Affine::identity(); n];
        G1::batch_normalize(&points, &mut bases);
        // scalars: random, plus small, zero and repeated values (common in advice columns)
        let mut scalars: Vec<Fr> = (0..n).map(|_| Fr::random(OsRng)).collect();
        for i in 0..n / 4 {
            scalars[i] = Fr::from((i % 7) as u64);
        }
        scalars[n / 2] = -Fr::ONE;
        scalars[n / 2 + 1] = Fr::ZERO;
        for k in [10usize, 12, 13, max_k] {
            let m = 1 << k;
            let a = multiexp_batch_affine(&scalars[..m], &bases[..m]);
            let b = multiexp_chunked(&scalars[..m], &bases[..m]);
            assert_eq!(a.to_affine(), b.to_affine(), "k = {}", k);
        }
        // odd length and a shorter coefficient vector than base vector
        let m = (1 << 13) + 517;
        let a = best_multiexp(&scalars[..m], &bases);
        let b = multiexp_chunked(&scalars[..m], &bases[..m]);
        assert_eq!(a.to_affine(), b.to_affine());
        // repeated bases (the same point many times => many doublings in the batch)
        let rep: Vec<G1Affine> = (0..(1 << 12)).map(|i| bases[i % 3]).collect();
        let a = multiexp_batch_affine(&scalars[..rep.len()], &rep);
        let b = multiexp_chunked(&scalars[..rep.len()], &rep);
        assert_eq!(a.to_affine(), b.to_affine());
    }
}

#[cfg(test)]
mod fft_tests {
    use ff::{Field, WithSmallOrderMulGroup};
    use halo2_proofs::arithmetic::{best_fft, eval_polynomial};
    use halo2_proofs::halo2curves::bn256::Fr;
    use halo2_proofs::poly::EvaluationDomain;
    use rand_core::OsRng;

    /// FFT / iFFT through the domain (whatever `FFT=` selects) against naive evaluation.
    #[test]
    fn fft_matches_naive_evaluation() {
        for k in [0u32, 1, 2, 4, 10, 13] {
            let domain = EvaluationDomain::<Fr>::new(3, k);
            let n = 1usize << k;
            let coeffs: Vec<Fr> = (0..n).map(|_| Fr::random(OsRng)).collect();
            let omega = domain.get_omega();
            let mut evals = coeffs.clone();
            best_fft(&mut evals, omega, k, domain.get_fft_data(n), false);
            for i in [0usize, 1, 2, n / 2, n - 1].into_iter().filter(|&i| i < n) {
                assert_eq!(evals[i], eval_polynomial(&coeffs, omega.pow_vartime([i as u64])), "k={} i={}", k, i);
            }
            // round trip through the domain's own conversions (uses the inverse twiddles)
            let back = domain.lagrange_to_coeff(domain.lagrange_from_vec(evals.clone()));
            assert_eq!(&back.values[..], &coeffs[..]);
            // extended domain (size 2^(k+2)) evaluated on the coset
            let ext = domain.coeff_to_extended(domain.coeff_from_vec(coeffs.clone()));
            let zeta = Fr::ZETA;
            let ext_omega = domain.get_extended_omega();
            for i in [0usize, 1, 5].into_iter().filter(|&i| i < ext.values.len()) {
                assert_eq!(ext.values[i], eval_polynomial(&coeffs, zeta * ext_omega.pow_vartime([i as u64])), "ext k={} i={}", k, i);
            }
            let back = domain.extended_to_coeff(ext);
            assert_eq!(&back[..n], &coeffs[..]);
        }
    }
}

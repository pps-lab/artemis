use core::num;
use std::{
  cmp::min, fmt::Debug, fs::File, io::{BufReader, Write}, path::{self, Path}, time::{Duration, Instant}
};
use crate::utils::helpers::{cplink1, cplink1_lite, cplink2, powers, setup, vanishing_on_set, verify1, verify1_lite, CpLink1Proof, VanishingDivisor};
use crate::utils::lego_cplink::{lego_cplink_prove, lego_cplink_setup, lego_cplink_verify, lego_pedersen_commit};
use bitvec::{domain::Domain, order::verify};
use ff::{Field, FromUniformBytes, WithSmallOrderMulGroup};
use group::{Group, GroupEncoding, prime::PrimeCurveAffine};
use halo2_proofs::{
  arithmetic::{eval_polynomial, kate_division}, circuit, dev::MockProver, helpers::SerdeCurveAffine, plonk::{keygen_pk, keygen_vk, VerifyingKey}, poly::{commitment::{Blind, Params, ParamsProver}, kzg::commitment::{HidingKZG, ParamsKZG}, Coeff, EvaluationDomain, LagrangeCoeff, Polynomial}, transcript::{
    self, Blake2bRead, Blake2bWrite, Challenge255, EncodedChallenge, Transcript, TranscriptRead, TranscriptReadBuffer, TranscriptWrite, TranscriptWriterBuffer
  }, SerdeFormat
};
use halo2curves::{bls12381::Bls12, bn256::pairing, group::Curve, pairing::{Engine, MultiMillerLoop}, serde::SerdeObject};
use rand::thread_rng;
use rand_core::OsRng;

use csv::Writer;
use rmp_serde::config;
use crate::{model::{ModelCircuit, GADGET_CONFIG}, utils::{artemis_link::{self, KzgLink, LinkPC, LinkShape, LinkWitness, ProverOutput}, helpers::get_public_values}};
//use halo2curves::{bn256, ::{EpAffine, Eq}};

pub fn get_kzg_params<E: Engine<G1Affine: SerdeCurveAffine, G2Affine: SerdeCurveAffine> + Debug>(params_dir: &str, degree: u32) -> ParamsKZG<E> {
  let rng = rand::thread_rng();
  let curve_type = E::type_of();
  let path = format!("{}_{curve_type}/{}.params", params_dir, degree);
  println!("Path: {}", path);
  let params_path = Path::new(&path);
  //let params = ParamsKZG::<E>::setup(degree, rng);
  if File::open(&params_path).is_err() {
    let params = ParamsKZG::<E>::setup(degree, rng);
    let mut buf = Vec::new();

    params.write(&mut buf).expect("Failed to write params");
    let mut file = File::create(&params_path).expect("Failed to create params file");
    file
      .write_all(&buf[..])
      .expect("Failed to write params to file");
  }

  let mut params_fs = File::open(&params_path).expect("couldn't load params");
  let params = ParamsKZG::<E>::read(&mut params_fs).expect("Failed to read params");
  params
}

/// The hiding generator pair (h = [gamma]G1, [gamma]G2) of the hiding KZG commitments, stored next to
/// the params as `hiding.params`: part of the setup like tau, and independent of it, so one pair serves all
/// sizes. Generated (toxic gamma, like `ParamsKZG::setup`) if missing.
pub fn get_kzg_hiding<E: Engine<G1Affine: SerdeCurveAffine, G2Affine: SerdeCurveAffine> + Debug>(params_dir: &str) -> HidingKZG<E> {
  let curve_type = E::type_of();
  let path = format!("{}_{curve_type}/hiding.params", params_dir);
  if File::open(&path).is_err() {
    let hiding = HidingKZG::<E>::setup(OsRng);
    let mut buf = Vec::new();
    hiding.write(&mut buf).expect("Failed to write the hiding generators");
    File::create(&path).and_then(|mut file| file.write_all(&buf)).expect("Failed to write the hiding generators to file");
  }
  let mut file = File::open(&path).expect("couldn't load the hiding generators");
  HidingKZG::<E>::read(&mut file).expect("Failed to read the hiding generators")
}

pub fn serialize(data: &Vec<u8>, path: &str) -> u64 {
  let mut file = File::create(path).unwrap();
  file.write_all(data).unwrap();
  file.metadata().unwrap().len()
}

pub fn time_circuit_kzg<
  E: Engine<
    G1Affine: SerdeCurveAffine,
    G2Affine: SerdeCurveAffine,
    Scalar: FromUniformBytes<64> + Ord + WithSmallOrderMulGroup<3> + SerdeObject,
  > + Debug + MultiMillerLoop
>(circuit: ModelCircuit<E::G1Affine>, commit_poly: bool, pedersen: bool, poly_col_len: usize, cp_link: bool, num_runs: usize, directory: String, c: usize, slow: bool, lego: bool) {
  let rng = rand::thread_rng();
  //println!("Num of total columns: {}, advice: {}, instance: {}, fixed: {}", total_columns, cs.num_advice_columns, cs.num_instance_columns, cs.num_fixed_columns);
  let start = Instant::now();

  let degree = circuit.k as u32;
  // Hiding KZG for every scheme (see `HidingKZG`): all commitments, halo2's and those of the CP-SNARKs, are
  // [p(tau)]G1 + r h, and every opening is hiding. The generator pair is part of the setup (`get_kzg_hiding`).
  let hiding = get_kzg_hiding::<E>(format!("{}/params_kzg", directory).as_str());
  let mut params = get_kzg_params(format!("{}/params_kzg", directory).as_str(), degree);
  params.set_hiding(hiding.clone());
  let circuit_duration = start.elapsed();
  println!(
    "Time elapsed in params construction: {:?}",
    circuit_duration
  );
  let mut circuit = circuit;

  let beta = E::Scalar::random(rand::thread_rng());

  let mut tensor_len = 0usize;
  // Sized by the weight count; the old 2^(k + poly_cols) hint is 2^34 elements (512 GiB) for poly_merged on resnet18.
  let mut poly_coeff: Vec<E::Scalar> = Vec::with_capacity(circuit.tensors.values().map(|t| t.len()).sum());

  for (tensor_idx, tensor) in circuit.tensors.clone() {
    for val in tensor.clone() {
      if tensor_len > 100 && tensor_len < 150 {println!("val: {:?}", val)}
      poly_coeff.push(val);
      if tensor_len == 0 {
        println!("Value: {:?}", val);
      }
      tensor_len += 1;
    }
    //println!("Tensor: {:?}, idx: {}", tensor, tensor_idx);
  }

  let poly: Polynomial<E::Scalar, Coeff> = Polynomial::from_coefficients_vec(poly_coeff.clone());

  // Artemis: the weight polynomials w_1, ..., w_l behind the external commitments, and the mask mu, which the
  // circuit holds in a first-phase cell (`Poly5Chip`), fresh for every proof. Zero knowledge: the commitments are
  // hiding (c = [w(tau)]G1 + r h, `KzgLink::commit`), so c_t and c_mu are uniform, and mu makes rho uniform.
  // Test aid: POLY_TAMPER=mu commits to another mask than the circuit's, which the verifier must reject.
  let weight_polys: Vec<Polynomial<E::Scalar, Coeff>> = if commit_poly {
    let num_commitments = GADGET_CONFIG.lock().unwrap().poly_commitments;
    circuit.committed_weights(num_commitments).into_iter().map(Polynomial::from_coefficients_vec).collect()
  } else {
    vec![]
  };
  let mask = E::Scalar::random(rand::thread_rng());
  let mask_poly = Polynomial::from_coefficients_vec(vec![mask]);
  circuit.mask = if std::env::var("POLY_TAMPER").map(|v| v == "mu").unwrap_or(false) { mask + E::Scalar::ONE } else { mask };

  // SRS for the weight polynomial: the smallest power of two >= its length (the number of weights). The circuit
  // SRS is reused by reference when it is large enough. (The previous rule, 2^(k + ceil(log2 ell)), is only equal
  // to this when the weights fill the poly columns; it oversized the IPA opening, whose cost is linear in the
  // params size, by 16x on mnist and 2x on mobilenet.)
  let mut poly_params_big;
  let poly_params: &ParamsKZG<E> = {
    let k_weights = (weight_polys.iter().map(|p| p.len()).max().unwrap_or(poly.len()).max(2) as u64).next_power_of_two().trailing_zeros();
    if commit_poly && k_weights > degree {
      poly_params_big = get_kzg_params(format!("{}/params_kzg", directory).as_str(), k_weights);
      poly_params_big.set_hiding(hiding.clone());
      &poly_params_big
    } else {
      &params
    }
  };

  if commit_poly {
    let beta_pows = (0..poly_col_len + 1).map(|i| beta.pow([i as u64])).rev().collect::<Vec<_>>();

    // while beta_pows.len() % poly_col_len != 0 {
    //   //inputs.push(&zero);
    //   beta_pows.push(E::Scalar::ZERO);
    // }
    while poly_coeff.len() % poly_col_len != 0  {
      poly_coeff.push(E::Scalar::ZERO);
    }
  
    circuit.beta_pows = beta_pows.clone();
  }

  let vk = keygen_vk(&params, &circuit).unwrap();
  let vk_duration = start.elapsed();
  println!(
    "Time elapsed in generating vkey: {:?}",
    vk_duration - circuit_duration
  );

  let pk = keygen_pk(&params, vk, &circuit).unwrap();
  let pk_duration = start.elapsed();
  println!(
    "Time elapsed in generating pkey: {:?}",
    pk_duration - vk_duration
  );

  let mut public_vals = vec![vec![]];
  // MockProver::run is only used to synthesize once and populate PUBLIC_VALS; it is dropped right after.
  let mock_prover = MockProver::run(degree, &circuit, public_vals.clone()).unwrap();
  if std::env::var("MOCK_VERIFY").is_ok() {
    // The run above used an empty instance column (it only fills PUBLIC_VALS); re-run with the
    // public values so that the copy constraints to the instance column are checked too.
    let mock_prover = MockProver::run(degree, &circuit, vec![get_public_values()]).unwrap();
    // MockProver reports "cell not assigned" for cells that a gate reads but that were assigned in a
    // different region. The Artemis gate reads the weight columns in place by design, so those
    // reports (and only those, for the Artemis regions) are ignored; any other failure aborts.
    match mock_prover.verify() {
      Ok(()) => println!("MockProver: all constraints satisfied"),
      Err(errs) => {
        let real: Vec<_> = errs
          .into_iter()
          .filter(|e| !(matches!(e, halo2_proofs::dev::VerifyFailure::CellNotAssigned { .. }) && format!("{}", e).contains("Artemis")))
          .collect();
        assert!(real.is_empty(), "MockProver failures:\n{}", real.iter().map(|e| format!("{}", e)).collect::<Vec<_>>().join("\n"));
        println!("MockProver: all constraints satisfied (cross-region weight reads of the Artemis gate ignored)");
      }
    }
  }
  let fill_duration = start.elapsed();
  println!(
    "Time elapsed in filling circuit (MockProver): {:?}",
    fill_duration - pk_duration
  );

  //let mut betas = vec![vec![]; poly_col_len];

  public_vals[0] = get_public_values();
  drop(mock_prover);
  // if commit_poly {
  //   public_vals[0][0] = rho;
  // }

  let public_vals_slice = public_vals.iter().map(|x| x.as_slice()).collect::<Vec<_>>();

  // Artemis (`poly`/`pedersen`): the external commitment to the weights is the CP-SNARK's input. It is
  // computed before the proof because the proof's transcript absorbs it before any challenge is drawn
  // (utils/artemis_link.rs); timed but not counted, like for Apollo/Lunar.
  // The two openings that link the weight polynomial p to the circuit are:
  //  (1) p opens to rho at the Fiat-Shamir challenge beta. Folded into halo2's batched multi-open argument
  //      (SHPLONK) when p fits the circuit SRS (the quotient would otherwise inherit p's degree); for larger
  //      models a standalone GWC opening with the weight SRS, on the same transcript.
  //  (2) the Poly5/Poly2 accumulator column opens to rho at omega^0 (Horner runs bottom-up, acc_0 = p(beta)).
  // Folding saves an MSM and an iFFT of size n per opening and two pairing checks.
  let num_commitments = GADGET_CONFIG.lock().unwrap().poly_commitments.max(1);
  let masked = !pedersen;
  let shape = LinkShape { acc_column: if pedersen { poly_col_len * 2 } else { poly_col_len * num_commitments }, num_commitments, masked };
  let weight_params = if std::ptr::eq(poly_params, &params) { None } else { Some(poly_params) };
  // The blinds r_t of the hiding commitments.
  let weight_blinds: Vec<Blind<E::Scalar>> = weight_polys.iter().map(|_| Blind(E::Scalar::random(rand::thread_rng()))).collect();
  let weight_coms: Vec<_> = if commit_poly {
    let commit_timer = Instant::now();
    let coms = weight_polys.iter().zip(&weight_blinds).map(|(poly, blind)| KzgLink::<E>::commit(poly_params, poly, *blind)).collect();
    println!("Weight commitment time (not counted): {:?}", commit_timer.elapsed());
    println!("Weight opening {}", if weight_params.is_none() { "folded into the circuit multi-open (k_weights <= k)" } else { "standalone (k_weights > k)" });
    coms
  } else {
    vec![]
  };
  println!("Weight commitments: {}, sizes: {:?}, masked: {}", weight_coms.len(), weight_polys.iter().map(|p| p.len()).collect::<Vec<_>>(), masked);

  let proof_timer = Instant::now();
  let (proof, prover_out) = if commit_poly {
    let witness = LinkWitness { polys: &weight_polys, blinds: &weight_blinds, mask: masked.then_some(&mask_poly) };
    artemis_link::prove::<KzgLink<E>, _, _>(&params, weight_params, &pk, &circuit, &public_vals_slice, shape, &weight_coms, &witness, rng.clone()).unwrap()
  } else {
    let mut transcript = Blake2bWrite::<_, E::G1Affine, Challenge255<_>>::init(vec![]);
    let out = KzgLink::<E>::create_circuit_proof(&params, &pk, &circuit, &public_vals_slice, rng.clone(), &mut transcript, &[]).unwrap();
    (transcript.finalize(), out)
  };
  let mut proving_time = proof_timer.elapsed();
  let ProverOutput { advice_lagrange, advice_blind, .. } = prover_out;
  // Size of a compressed G1 point (proof elements are counted compressed, like the halo2 transcript).
  let point_len = E::G1Affine::identity().to_bytes().as_ref().len();
  println!("Proving time: {:?}", proving_time);
  let mut proof_size = proof.len();
  println!("Proof size: {}", proof.len());
  let transcript_read: Blake2bRead<&[u8], <E as Engine>::G1Affine, Challenge255<<E as Engine>::G1Affine>> = Blake2bRead::<_, _, Challenge255<_>>::init(&proof[..]);
  let mut proof_transcript = transcript_read.clone();
  let mut verifying_time = vec![Duration::new(0, 0); num_runs];
  // if commit_poly {
  //   public_vals[0][0] = rho;
  // }

  let mut advice_com = vec![];
  for _ in 0..advice_lagrange.len() {
    advice_com.push(proof_transcript.read_point().unwrap().to_curve());
  }
  //let slow = false;
  // LegoSNARK CP_link (see utils/lego_cplink.rs). Same circuit layout as Apollo: the weights are
  // copied into the first `poly_col_len` advice columns, `size` rows each (column-major).
  if lego {
    let ell = poly_col_len;
    assert!(ell >= 1, "cp_link_lego needs poly_cols >= 1 (the columns holding the weights)");
    let n = params.n() as usize;
    let size = (poly_coeff.len() + ell - 1) / ell;
    println!("LegoSNARK CP_link: {} weights in {} columns x {} rows (2^{} rows per column)", poly_coeff.len(), ell, size, circuit.k);

    // Sanity: the linked advice columns really hold the weights at the expected positions, and the
    // commitments read from the transcript are the commitments to those columns.
    for (idx, w) in poly_coeff.iter().enumerate() {
      assert_eq!(advice_lagrange[idx / size][idx % size], *w, "weight {} not found in advice column {} row {}", idx, idx / size, idx % size);
    }
    for i in 0..ell {
      assert_eq!(params.commit_lagrange(&advice_lagrange[i], Blind(advice_blind[i])), advice_com[i], "advice commitment {} does not match the transcript", i);
    }

    let setup_timer = Instant::now();
    let crs = lego_cplink_setup::<E>(&params, ell, size, poly_coeff.len());
    println!("LegoSNARK CP_link setup time (not counted): {:?}", setup_timer.elapsed());

    // Pedersen commitment to the weights: the "commit" phase (input of CP_link), timed and printed but not
    // counted towards the prover time (same convention as poly, cp_link+ and cp_link).
    let r = E::Scalar::random(rand::thread_rng());
    let commit_timer = Instant::now();
    let weight_com = lego_pedersen_commit::<E>(&crs, r, &poly_coeff).to_affine();
    println!("LegoSNARK CP_link weight commitment time (not counted): {:?}", commit_timer.elapsed());

    let prove_timer = Instant::now();
    let pi = lego_cplink_prove::<E>(&crs, r, &advice_lagrange[..ell], &advice_blind[..ell]).to_affine();
    let prove_time = prove_timer.elapsed();
    println!("LegoSNARK CP_link proof time: {:?}", prove_time);
    proving_time += prove_time;
    proof_size += pi.to_bytes().as_ref().len(); // compressed, like the halo2 transcript

    let advice_coms_affine: Vec<E::G1Affine> = advice_com[..ell].iter().map(|c| c.to_affine()).collect();
    for i in 0..num_runs {
      let vfy_timer = Instant::now();
      assert!(lego_cplink_verify::<E>(&crs, pi, weight_com, &advice_coms_affine), "LegoSNARK CP_link proof did not verify");
      let vfy_time = vfy_timer.elapsed();
      println!("LegoSNARK CP_link verify time: {:?}", vfy_time);
      verifying_time[i] += vfy_time;
    }
  } else if cp_link {
    if poly_col_len < 1 && slow {
      // slow
      println!("Slow CPLINK");
      let col_size = circuit.k;
      let witness_size =  poly_coeff.len();
      let l = c;
      let size = (witness_size + l - 1) / l;
      let (HH, thetas, zs, z_v, z_last, zhats, z_coms, zhat_coms) = setup(col_size as u32, witness_size, l, &params);
      let vals = (0..l).map(|y| if y < l - 1 {poly_coeff[y*size..(y+1)*size].to_vec()} else {poly_coeff[y*size..].to_vec()}).collect::<Vec<_>>();
      //let vals = (0..l).map(|y| (0..size).map(|x| poly_coeff[y + l * x]).collect::<Vec<_>>()).collect::<Vec<_>>();
      let coeffs = vals.iter().map(|x| HH.lagrange_from_vec(x.clone())).collect::<Vec<_>>();
      //let us = coeffs.iter().map(|x| HH.lagrange_to_coeff(x.clone())).collect::<Vec<_>>();
      //let us = advice_lagrange.clone();
      let polys: Vec<_> = advice_lagrange.iter().map(|poly |HH.lagrange_to_coeff(poly.clone())).collect();
      //println!("Sum: {:?}", sum);
      //let u_coms = us.iter().map(|u| params.commit_g1(u)).collect();
      //let u_coms = advice_com.clone();
      //let u_coms = vec![E::G1::identity(); c];
      let z_v_com = params.commit_g2(&z_v);
      // Divisor-only precomputation for the O(n log n) division (setup, not timed).
      let z_v_div = VanishingDivisor::new(col_size as u32, &z_v);
      let u = HH.lagrange_to_coeff(HH.lagrange_from_vec(poly_coeff.clone()));
      // The weight commitment (statement, hiding): computed before the proof, not counted.
      let u_blind = E::Scalar::random(rand::thread_rng());
      let u_com = params.commit(&u, Blind(u_blind));
      // [z_v(tau)]G1 for CP_link1's opening element (setup, not timed).
      let z_v_g1 = params.commit_g1(&z_v);
      let (uprimes, uprime_coms, uprime_blinds, cp2_prove, cp2_vfy, cp2_proof_size) = cplink2(thetas, HH.clone(), u, z_v.clone(), z_v_com, u_com, u_blind, params.clone());
      proof_size += cp2_proof_size;
      proving_time += cp2_prove;
      for i in 0..num_runs {
        verifying_time[i] += cp2_vfy;
      }
      for i in 0..uprimes.len() {
        //let (q, mut uhat) = poly_divmod(poly, &z);   
        let poly_coeff = HH.lagrange_to_coeff(advice_lagrange[i].clone());//polys[i].clone();

        // The advice commitment the proof links to (statement): the one in the halo2 transcript.
        let bigc = params.commit(&poly_coeff, Blind(advice_blind[i]));
        assert_eq!(bigc, advice_com[i], "advice commitment {} does not match the transcript", i);
        let chat = uprime_coms[i];
        let (cp1_proof, cplink_time) = cplink1_lite(&uprimes[i], &chat, uprime_blinds[i], &bigc, advice_blind[i], &z_v_div, &z_v_g1, &poly_coeff, &params);
        proving_time += cplink_time;
        // Proof elements per column (compressed): c', d_small, d and the opening element pi. chat (u'_i's
        // commitment, from CP_link2) and bigc (advice commitment) are statement elements here.
        proof_size += CpLink1Proof::<E>::NUM_POINTS * point_len;
        for i in 0..num_runs {
          verifying_time[i] += verify1_lite(&cp1_proof, chat, bigc, &params, z_v_com);
        }
      }
      // let (chats, ds, cprimes, wcom, bigc, d, x, zz, cp1_prove) = cplink1(uprimes, zs, zhats, u, params.clone(), z_last, HH);
      // proving_time += cp1_prove + cp2_prove;
      // for i in 0..num_runs {
      //   let cp1_vfy = verify1(&cprimes, &chats, &ds, &params,&z_coms, &zhat_coms, wcom, bigc, d, x, zz);
      //   let vfy_total = cp1_vfy + cp2_vfy;
      //   verifying_time[i] += vfy_total;
      // }
    } else if poly_col_len >= 1 {
      println!("Apollo, cols: {:?}, rows: {:?}", c, circuit.k);
      //fast
      let domain = EvaluationDomain::<E::Scalar>::new(1, params.k());
      let size = (poly_coeff.len() + poly_col_len - 1) / poly_col_len;
      println!("Size: {:?}", size);
      let domain_vals = powers(domain.get_omega()).take(size as usize).collect::<Vec<_>>();
      // let domain_vals = (0..poly_col_len).map(|i| domain_vals[(i * poly_coeff.len() / poly_col_len)..((i + 1) * poly_coeff.len() / poly_col_len)].to_vec()).collect::<Vec<_>>() ;
      let z = vanishing_on_set(&domain_vals);
      //let z = Polynomial::from_coefficients_vec(vec![E::Scalar::one()]);
      let z_com = params.commit_g2(&z);
      // Divisor-only precomputation for the O(n log n) division (setup, not timed).
      let z_div = VanishingDivisor::new(params.k(), &z);
      //println!("poly sum: {:?}", poly_sum);
      //println!("z: {:?}", z);
      let polys_lagrange = (0..poly_col_len).map(|x| {
        let poly: Polynomial<E::Scalar, LagrangeCoeff> = if x < poly_col_len - 1 {
          domain.lagrange_from_vec(poly_coeff[(x * size)..((x + 1) * size)].to_vec())
        } else {
          domain.lagrange_from_vec(poly_coeff[(x * size)..].to_vec())
        };
        poly
      }).collect::<Vec<_>>();

      let uhats: Vec<_> = polys_lagrange.iter().map(|poly| z_div.divmod(&domain.lagrange_to_coeff(poly.clone())).1).collect();
      // The weight commitments (statement, hiding): computed before the proof, not counted.
      let chat_blinds: Vec<E::Scalar> = uhats.iter().map(|_| E::Scalar::random(rand::thread_rng())).collect();
      let chats: Vec<_> = uhats.iter().zip(&chat_blinds).map(|(uhat, blind)| params.commit(&uhat, Blind(*blind))).collect();
      // [z(tau)]G1 for CP_link1's opening element (setup, not timed).
      let z_g1 = params.commit_g1(&z);
      for i in 0..polys_lagrange.len() {
        //let (q, mut uhat) = poly_divmod(poly, &z);   
        let poly_coeff = domain.lagrange_to_coeff(advice_lagrange[i].clone());//polys[i].clone();

       //let chat = E::G1::identity();///advice_com[i];
        // The advice commitment the proof links to is the one in the halo2 transcript (first-phase
        // columns 0..poly_col_len come first in the transcript).
        let bigc = advice_com[i];
        debug_assert_eq!(params.commit(&poly_coeff, Blind(advice_blind[i])), bigc);
        let chat = chats[i];
        let (cp1_proof, cplink_time) = cplink1_lite(&uhats[i], &chat, chat_blinds[i], &bigc, advice_blind[i], &z_div, &z_g1, &poly_coeff, &params);
        proving_time += cplink_time;
        // Proof elements per column (compressed): c', d_small, d and the opening element pi. chat (weight
        // commitment) and bigc (advice commitment) are statement elements.
        proof_size += CpLink1Proof::<E>::NUM_POINTS * point_len;
        for i in 0..num_runs {
          verifying_time[i] += verify1_lite(&cp1_proof, chat, bigc, &params, z_com);
        }
      }
    } else {
      println!("Fast CPLINK");
      let col_size = circuit.k;
      let witness_size =  poly_coeff.len();
      let size = (witness_size + c - 1) / c;
      let chunks_per_column = std::cmp::min((1 << circuit.k) / size, c);
      println!("Chunks per column: {:?}", chunks_per_column);
      let l = chunks_per_column;
      let (HH, thetas, zs, z_v, z_last, zhats, z_coms, zhat_coms) = setup(col_size as u32, size * chunks_per_column, l, &params);
      let poly_col_len = (poly_coeff.len() + (1 << circuit.k) - 1) / (1 << circuit.k);
      let poly_coeff = poly_coeff[..min(poly_col_len * chunks_per_column * size, poly_coeff.len())].to_vec();
      let vals = (0..c).map(|y| if y < c - 1 {poly_coeff[y*size..(y+1)*size].to_vec()} else {poly_coeff[y*size..].to_vec()}).collect::<Vec<_>>();
      //let poly_col_len = 3;
      //let vals = (0..l).map(|y| (0..size).map(|x| poly_coeff[y + l * x]).collect::<Vec<_>>()).collect::<Vec<_>>();
      //let coeffs = vals.iter().map(|x| HH.lagrange_from_vec(x.clone())).collect::<Vec<_>>();
      //let us = coeffs.iter().map(|x| HH.lagrange_to_coeff(x.clone())).collect::<Vec<_>>();
      //let us = advice_lagrange.clone();
      //let polys: Vec<_> = advice_lagrange.iter().map(|poly |HH.lagrange_to_coeff(poly.clone())).collect();
      //println!("Sum: {:?}", sum);
      //let u_coms = us.iter().map(|u| params.commit_g1(u)).collect();
      //let u_coms = advice_com.clone();
      //let u_coms = vec![E::G1::identity(); c];

      let z_v_com = params.commit_g2(&z_v);
      let z_v_div = VanishingDivisor::new(col_size as u32, &z_v);
      // [z_v(tau)]G1 for CP_link1's opening element (setup, not timed).
      let z_v_g1 = params.commit_g1(&z_v);
      println!("poly_cols {:?}, chunks per column: {:?}", poly_col_len, chunks_per_column);
      for j in 0..poly_col_len {
        println!("j: {}, chunks_per_col: {}, j*c: {}", j, chunks_per_column, j*chunks_per_column);
        let evals =  if j < poly_col_len - 1 {
          vals[j*chunks_per_column..(j+1)*chunks_per_column].iter().flatten().map(|x| *x).collect::<Vec<E::Scalar>>()
        } else {
          vals[j*chunks_per_column..].iter().flatten().map(|x| *x).collect::<Vec<E::Scalar>>()
        };
        let chunks_left = std::cmp::min(c - (j) * chunks_per_column, chunks_per_column);
        println!("Chunks left {:?}", chunks_left);
        let u = HH.lagrange_to_coeff(HH.lagrange_from_vec(evals.clone()));
        // The weight commitment (statement, hiding): computed before the proof, not counted.
        let u_blind = E::Scalar::random(rand::thread_rng());
        let u_com = params.commit(&u, Blind(u_blind));
        let (uprimes, uprime_coms, uprime_blinds, cp2_prove, cp2_vfy, cp2_proof_size) = cplink2(thetas[..chunks_left].to_vec().clone(), HH.clone(), u, z_v.clone(), z_v_com, u_com, u_blind, params.clone());
        proof_size += cp2_proof_size;
        proving_time += cp2_prove;
        for i in 0..num_runs {
          verifying_time[i] += cp2_vfy;
        }
        for i in 0..uprimes.len() {
          //let (q, mut uhat) = poly_divmod(poly, &z);   
          let column = i + j*chunks_per_column;
          let witness_poly_coeff = HH.lagrange_to_coeff(advice_lagrange[column].clone());//polys[i].clone();

          // The advice commitment the proof links to (statement): the one in the halo2 transcript.
          let bigc = params.commit(&witness_poly_coeff, Blind(advice_blind[column]));
          assert_eq!(bigc, advice_com[column], "advice commitment {} does not match the transcript", column);
          let chat = uprime_coms[i];
          let (cp1_proof, cplink_time) = cplink1_lite(&uprimes[i], &chat, uprime_blinds[i], &bigc, advice_blind[column], &z_v_div, &z_v_g1, &witness_poly_coeff, &params);
          proving_time += cplink_time;
          // Proof elements per column (compressed): c', d_small, d and the opening element pi. chat (u'_i's
          // commitment, from CP_link2) and bigc (advice commitment) are statement elements here.
          proof_size += CpLink1Proof::<E>::NUM_POINTS * point_len;
          for i in 0..num_runs {
            verifying_time[i] += verify1_lite(&cp1_proof, chat, bigc, &params, z_v_com);
          }
        }
      }

      //fast
      // println!("Fast CPLink");
      // let domain = EvaluationDomain::<E::Scalar>::new(1, params.k());
      // let size = (poly_coeff.len() + c - 1) / c;
      // let domain_vals = powers(domain.get_omega()).take(size as usize).collect::<Vec<_>>();
      // // let domain_vals = (0..poly_col_len).map(|i| domain_vals[(i * poly_coeff.len() / poly_col_len)..((i + 1) * poly_coeff.len() / poly_col_len)].to_vec()).collect::<Vec<_>>() ;
      // let z = vanishing_on_set(&domain_vals);
      // //let z = Polynomial::from_coefficients_vec(vec![E::Scalar::one()]);
      // let z_com = params.commit_g2(&z);
      // //println!("poly sum: {:?}", poly_sum);
      // //println!("z: {:?}", z);
      // let polys_lagrange = (0..c).map(|x| {
      //   let poly: Polynomial<E::Scalar, LagrangeCoeff> = if x < c - 1 {
      //     domain.lagrange_from_vec(poly_coeff[(x * size)..((x + 1) * size)].to_vec())
      //   } else {
      //     domain.lagrange_from_vec(poly_coeff[(x * size)..].to_vec())
      //   };
      //   poly
      // }).collect::<Vec<_>>();

      // let uhats: Vec<_> = polys_lagrange.iter().map(|poly| poly_divmod(&domain.lagrange_to_coeff(poly.clone()), &z).1).collect();
      // let chats: Vec<_> = uhats.iter().map(|uhat| params.commit_g1(&uhat)).collect();
      // for i in 0..c {
      //   //let (q, mut uhat) = poly_divmod(poly, &z);   
      //   let poly_coeff = domain.lagrange_to_coeff(advice_lagrange[i].clone());//polys[i].clone();

      //  //let chat = E::G1::identity();///advice_com[i];
      //   let polycom = params.commit_g1(&poly_coeff);
      //   let (chat, d_small, cprime, wcom, bigc, d, x, zz, cplink_time) = cplink1_lite(&uhats[i], &chats[i], &polycom, &z, &poly_coeff, &params, &domain);
      //   proving_time += cplink_time;
      //   proof_size += cprime.to_affine().to_raw_bytes().len() + chat.to_affine().to_raw_bytes().len() + d_small.to_affine().to_raw_bytes().len();
      //   proof_size += wcom.to_affine().to_raw_bytes().len() + bigc.to_affine().to_raw_bytes().len() + d.to_affine().to_raw_bytes().len();
      //   proof_size += zz.to_raw_bytes().len();  
      //   for i in 0..num_runs {
      //     verifying_time[i] += verify1_lite(cprime, chat, d_small, &params, z_com, bigc, d);
      //   }
      // }
    }
  }

  for i in 0..num_runs {
    let vfy_timer = Instant::now();
    if commit_poly {
      artemis_link::verify::<KzgLink<E>>(&params, weight_params, pk.get_vk(), &public_vals_slice, shape, &weight_coms, &proof).expect("Artemis proof did not verify");
    } else {
      KzgLink::<E>::verify_circuit_proof(&params, pk.get_vk(), &public_vals_slice, &mut transcript_read.clone(), &[]).expect("proof did not verify");
    }
    verifying_time[i] += vfy_timer.elapsed();
  }

  println!("Verifying time: {:?}", verifying_time);

  // Create a file to write the CSV to
  let file = File::create("results/output.csv").unwrap();

  // Create a CSV writer
  let mut wtr = Writer::from_writer(file);

  // Write the header row
  wtr.write_record(&["Prover time", "Verifier time", "Proof size"]).unwrap();
  // Write some rows of data
  let proving_time_str = format!("{:?}", proving_time);
  let verifying_time_str = format!("{:?}", verifying_time);
  wtr.write_record(&[proving_time_str, verifying_time_str, proof_size.to_string()]).unwrap();
  // Flush and finish writing
  wtr.flush().unwrap();

  println!("CSV file created successfully.");
}

//Standalone verification
pub fn verify_circuit_kzg<
  E: Engine<
    G1Affine: SerdeCurveAffine,
    G2Affine: SerdeCurveAffine,
    Scalar: FromUniformBytes<64> + Ord + WithSmallOrderMulGroup<3> + SerdeObject,
  > + Debug + MultiMillerLoop
>(
  circuit: ModelCircuit<E::G1Affine>,
  vkey_fname: &str,
  proof_fname: &str,
  public_vals_fname: &str,
) {
  let degree = circuit.k as u32;
  let params = get_kzg_params::<E>("~/params_kzg", degree);
  println!("Loaded the parameters");

  let vk = VerifyingKey::read::<BufReader<File>, ModelCircuit<E::G1Affine>>(
    &mut BufReader::new(File::open(vkey_fname).unwrap()),
    SerdeFormat::RawBytes,
    (),
  )
  .unwrap();
  println!("Loaded vkey");

  let proof = std::fs::read(proof_fname).unwrap();

  let public_vals_u8 = std::fs::read(&public_vals_fname).unwrap();
  let public_vals: Vec<E::Scalar> = public_vals_u8
    .chunks(32)
    .map(|chunk| E::Scalar::from_uniform_bytes(chunk.try_into().expect("conversion failed")))
    .collect();

  let mut transcript = Blake2bRead::<_, _, Challenge255<_>>::init(&proof[..]);

  let start = Instant::now();
  let verify_start = start.elapsed();
  KzgLink::<E>::verify_circuit_proof(&params, &vk, &[public_vals.as_slice()], &mut transcript, &[]).expect("proof did not verify");
  let verify_duration = start.elapsed();
  println!("Verifying time: {:?}", verify_duration - verify_start);
  println!("Proof verified!")
}

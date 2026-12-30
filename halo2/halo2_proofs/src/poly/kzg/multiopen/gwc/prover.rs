use super::{construct_intermediate_sets, ChallengeU, ChallengeV, Query};
use crate::arithmetic::{eval_polynomial, kate_division, powers, CurveAffine};
use crate::helpers::SerdeCurveAffine;
use crate::poly::commitment::ParamsProver;
use crate::poly::commitment::Prover;
use crate::poly::kzg::commitment::{KZGCommitmentScheme, ParamsKZG};
use crate::poly::query::ProverQuery;
use crate::poly::Rotation;
use crate::poly::{
    commitment::{Blind, Params},
    Coeff, Polynomial,
};
use crate::transcript::{EncodedChallenge, TranscriptWrite};

use ff::{Field, PrimeField};
use group::Curve;
use halo2curves::pairing::Engine;
use rand_core::RngCore;
use std::fmt::Debug;
use std::io::{self, Write};
use std::marker::PhantomData;

/// Concrete KZG prover with GWC variant
#[derive(Debug)]
pub struct ProverGWC<'params, E: Engine> {
    params: &'params ParamsKZG<E>,
}

/// Create a multi-opening proof
impl<'params, E: Engine + Debug> Prover<'params, KZGCommitmentScheme<E>> for ProverGWC<'params, E>
where
    E::Scalar: PrimeField,
    E::G1Affine: SerdeCurveAffine,
    E::G2Affine: SerdeCurveAffine,
{
    const QUERY_INSTANCE: bool = false;

    fn new(params: &'params ParamsKZG<E>) -> Self {
        Self { params }
    }

    /// Create a multi-opening proof.
    ///
    /// Hiding params (see `HidingKZG`; every commitment is `C = [p(τ)]G1 + r·h` with the
    /// query's blind r): each witness gets a random blind, W_i = [w_i(τ)]G1 + s_i·h, and after
    /// the challenge u the prover sends π = [sum_i u^i (z_i s_i + R_i) − τ sum_i u^i s_i]G1,
    /// where R_i = sum_j v^j r_ij combines the blinds of the queries at point z_i. The verifier
    /// checks e(sum_i u^i W_i, [τ]G2) · e(F, −G2) · e(π, [γ]G2) = 1. With plain params the proof
    /// is the usual one.
    fn create_proof<
        'com,
        Ch: EncodedChallenge<E::G1Affine>,
        T: TranscriptWrite<E::G1Affine, Ch>,
        R,
        I,
    >(
        &self,
        mut rng: R,
        transcript: &mut T,
        queries: I,
    ) -> io::Result<()>
    where
        I: IntoIterator<Item = ProverQuery<'com, E::G1Affine>> + Clone,
        R: RngCore,
    {
        let hiding = self.params.hiding().is_some();
        let v: ChallengeV<_> = transcript.squeeze_challenge_scalar();
        let commitment_data = construct_intermediate_sets(queries);
        // Hiding: (z_i, s_i, R_i) per point.
        let mut hiding_terms: Vec<(E::Scalar, E::Scalar, E::Scalar)> = vec![];

        for commitment_at_a_point in commitment_data.iter() {
            let z = commitment_at_a_point.point;
            let (poly_batch, eval_batch) = commitment_at_a_point
                .queries
                .iter()
                .zip(powers(*v))
                .map(|(query, power_of_v)| {
                    assert_eq!(query.get_point(), z);

                    let poly = query.get_commitment().poly;
                    let eval = query.get_eval();

                    (poly.clone() * power_of_v, eval * power_of_v)
                })
                .reduce(|(poly_acc, eval_acc), (poly, eval)| (poly_acc + &poly, eval_acc + eval))
                .unwrap();

            let poly_batch = &poly_batch - eval_batch;
            let witness_poly = Polynomial {
                values: kate_division(&poly_batch.values, z),
                _marker: PhantomData,
            };
            let s_i = if hiding { E::Scalar::random(&mut rng) } else { E::Scalar::ZERO };
            let w = self.params.commit(&witness_poly, Blind(s_i)).to_affine();
            if hiding {
                let blind_sum = commitment_at_a_point
                    .queries
                    .iter()
                    .zip(powers(*v))
                    .map(|(query, power_of_v)| query.get_commitment().blind.0 * power_of_v)
                    .fold(E::Scalar::ZERO, |acc, x| acc + x);
                hiding_terms.push((z, s_i, blind_sum));
            }

            transcript.write_point(w)?;
        }

        if hiding {
            let u: ChallengeU<_> = transcript.squeeze_challenge_scalar();
            let (mut b, mut s) = (E::Scalar::ZERO, E::Scalar::ZERO);
            for ((z, s_i, blind_sum), power_of_u) in hiding_terms.into_iter().zip(powers(*u)) {
                b += power_of_u * (z * s_i + blind_sum);
                s += power_of_u * s_i;
            }
            let pi = self.params.g[0] * b - self.params.g[1] * s;
            transcript.write_point(pi.to_affine())?;
        }
        Ok(())
    }
}

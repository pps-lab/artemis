use std::{marker::PhantomData, rc::Rc};

use halo2_proofs::{
  circuit::{AssignedCell, Layouter, Region, Value},
  halo2curves::ff::PrimeField,
  plonk::{ConstraintSystem, Error, Expression},
  poly::Rotation,
};

use super::gadget::{GadgetConfig, GadgetType};

type PolyConfig = GadgetConfig;

/// Artemis (Horner): in-circuit evaluation of the masked combination of the committed weights at the
/// Fiat-Shamir challenges `alpha`, `beta` (paper, Figures 5 and 7):
///
///   rho = mu + sum_{t=1..l} alpha^t * w_t(beta),     w_t(X) = sum_i w_{t,i} X^i.
///
/// Columns (`columns_poly`): `l` groups of `m` first-phase weight columns, then the second-phase
/// accumulator `acc`. Rows:
///
///   row 0          the mask mu in the first weight column; acc_0 = mu + acc_1 = rho (mask selector)
///   rows 1..=R     weight i of commitment t in column (t-1)*m + i % m, row 1 + i / m (Horner selector):
///                  acc_r = sum_t alpha^t * sum_j w_{t, (r-1)*m + j} * beta^j + beta^m * acc_{r+1}
///   row R + 1      acc_{R+1} = 0 (anchor)
///
/// R is the row count of the longest commitment; all other weight cells in rows 1..=R are constrained
/// to zero, so a commitment cannot hide extra coefficients in the padding.
///
/// Zero knowledge needs nothing here: the commitments are hiding (IPA, and the hiding variant of KZG), and the
/// uniform mask makes rho uniform (`utils/artemis_link.rs`).
///
/// The mask is a first-phase cell: it is fixed before alpha and beta. (In the accumulator column, e.g. as
/// the anchor, the prover could choose it after the challenges and cancel any difference between the
/// weights and the commitments.) Placing it in a weight column at a row of its own needs no extra advice
/// column and no extra query: both gates read the weight columns at the current row and `acc` at the
/// current and the next row.
///
/// The gates read the weight cells in place (no copy constraints), so the weights and the accumulator must
/// start at the same row. The accumulator is assigned in every synthesize pass (keygen included) so that
/// the selectors exist.
pub struct Poly5Chip<F: PrimeField> {
  config: Rc<PolyConfig>,
  alpha: Value<F>,
  beta: Value<F>,
  /// The committed weight vectors w_1, ..., w_l in natural order, without padding.
  weights: Vec<Vec<F>>,
  mask: F,
  _marker: PhantomData<F>,
}

impl<F: PrimeField> Poly5Chip<F> {
  pub fn construct(config: Rc<PolyConfig>, alpha: Value<F>, beta: Value<F>, weights: Vec<Vec<F>>, mask: F) -> Self {
    assert_eq!(weights.len(), config.poly_commitments.max(1), "one weight vector per commitment");
    assert_eq!(config.columns_poly.len(), weights.len() * config.poly_ell + 1, "poly_ell weight columns per commitment and the accumulator");
    assert!(config.use_selectors, "the Artemis gates need selectors");
    Self { config, alpha, beta, weights, mask, _marker: PhantomData }
  }

  pub fn configure(meta: &mut ConstraintSystem<F>, gadget_config: GadgetConfig) -> GadgetConfig {
    let selector = meta.selector();
    let mask_selector = meta.selector();
    // poly_merged: the accumulator shares its region with the weights, which are assigned before the
    // constants, so the zero anchor `acc_{R+1} = 0` is enforced by a selector instead of a copy
    // constraint to the zero constant.
    let anchor_selector = if gadget_config.poly_merged { Some(meta.selector()) } else { None };
    let columns = gadget_config.columns_poly.clone();
    let m = gadget_config.poly_ell;
    let num_commitments = gadget_config.poly_commitments.max(1);
    assert!(m >= 1 && columns.len() == num_commitments * m + 1);
    let acc = columns[num_commitments * m];

    meta.create_gate("Artemis Horner gate", |meta| {
      let s = meta.query_selector(selector);
      let s_mask = meta.query_selector(mask_selector);
      let s_anchor = anchor_selector.map(|a| meta.query_selector(a));
      let alpha: Expression<F> = gadget_config.alpha.expr();
      let beta: Expression<F> = gadget_config.beta.expr();
      // 1, beta, ..., beta^m
      let mut beta_pows = vec![Expression::Constant(F::ONE)];
      for _ in 0..m {
        let last = beta_pows.last().unwrap().clone();
        beta_pows.push(last * beta.clone());
      }
      let out = meta.query_advice(acc, Rotation::cur());
      let next = meta.query_advice(acc, Rotation::next());
      let mut res = next.clone() * beta_pows[m].clone();
      let mut alpha_pow = alpha.clone();
      for t in 0..num_commitments {
        let mut group = meta.query_advice(columns[t * m], Rotation::cur());
        for j in 1..m {
          group = group + meta.query_advice(columns[t * m + j], Rotation::cur()) * beta_pows[j].clone();
        }
        res = res + group * alpha_pow.clone();
        alpha_pow = alpha_pow * alpha.clone();
      }
      let mask = meta.query_advice(columns[0], Rotation::cur());
      let mut constraints = vec![s * (out.clone() - res), s_mask * (out.clone() - mask - next)];
      if let Some(s_anchor) = s_anchor {
        constraints.push(s_anchor * out);
      }
      constraints
    });

    let mut selectors = gadget_config.selectors;
    let mut poly_selectors = vec![selector, mask_selector];
    if let Some(a) = anchor_selector {
      poly_selectors.push(a);
    }
    selectors.insert(GadgetType::Poly5, poly_selectors);

    GadgetConfig { selectors, ..gadget_config }
  }

  /// Number of Horner rows R.
  fn rows(&self) -> usize {
    let m = self.config.poly_ell;
    self.weights.iter().map(|w| (w.len() + m - 1) / m).max().unwrap()
  }

  /// Assigns the first-phase cells (mask, weights, zero padding) at rows `0..=R` of `region`. Returns the
  /// weight cells of each commitment, in natural order.
  pub fn assign_weights(&self, region: &mut Region<'_, F>, zero: &AssignedCell<F, F>) -> Result<Vec<Vec<AssignedCell<F, F>>>, Error> {
    let m = self.config.poly_ell;
    let cols = &self.config.columns_poly;
    let rows = self.rows();
    region.assign_advice(|| "mask", cols[0], 0, || Value::known(self.mask))?;
    let mut cells = Vec::with_capacity(self.weights.len());
    for (t, weights) in self.weights.iter().enumerate() {
      let mut group = Vec::with_capacity(weights.len());
      for (i, w) in weights.iter().enumerate() {
        group.push(region.assign_advice(|| "weight", cols[t * m + i % m], 1 + i / m, || Value::known(*w))?);
      }
      for i in weights.len()..rows * m {
        let pad = region.assign_advice(|| "padding", cols[t * m + i % m], 1 + i / m, || Value::known(F::ZERO))?;
        region.constrain_equal(pad.cell(), zero.cell())?;
      }
      cells.push(group);
    }
    Ok(cells)
  }

  /// Accumulator values `acc_0..=acc_{R+1}` (`acc_{R+1} = 0`, `acc_0 = rho`).
  fn accumulator_values(&self) -> Vec<Value<F>> {
    let m = self.config.poly_ell;
    let rows = self.rows();
    let mut vals = vec![Value::known(F::ZERO); rows + 2];
    // alpha^t * beta^j for column (t-1)*m + j
    let coeffs: Vec<Value<F>> = (0..self.weights.len() * m)
      .map(|c| self.alpha.map(|a| a.pow([(c / m) as u64 + 1])) * self.beta.map(|b| b.pow([(c % m) as u64])))
      .collect();
    let beta_m = self.beta.map(|b| b.pow([m as u64]));
    for r in (0..rows).rev() {
      let mut e = vals[r + 2] * beta_m;
      for (t, weights) in self.weights.iter().enumerate() {
        for j in 0..m {
          if let Some(w) = weights.get(r * m + j) {
            e = e + coeffs[t * m + j] * Value::known(*w);
          }
        }
      }
      vals[r + 1] = e;
    }
    vals[0] = vals[1] + Value::known(self.mask);
    // Test aid: POLY_TAMPER=1 perturbs rho = acc_0, which must make the mask gate (MockProver) and the
    // CP-link check fail.
    if std::env::var("POLY_TAMPER").map(|v| v == "1").unwrap_or(false) {
      vals[0] = vals[0].map(|v| v + F::ONE);
    }
    vals
  }

  /// Assigns the accumulator at rows `0..=R+1` of `region` and enables the selectors. Returns the cell at
  /// row 0 (rho) and the anchor at row R + 1.
  fn assign_accumulator(&self, region: &mut Region<'_, F>) -> Result<(AssignedCell<F, F>, AssignedCell<F, F>), Error> {
    let cols = &self.config.columns_poly;
    let acc = cols[cols.len() - 1];
    let sels = self.config.selectors.get(&GadgetType::Poly5).unwrap();
    let mut cells = vec![];
    for (r, val) in self.accumulator_values().into_iter().enumerate() {
      if r == 0 {
        sels[1].enable(region, r)?;
      } else if r <= self.rows() {
        sels[0].enable(region, r)?;
      }
      let cell = region.assign_advice(|| "acc", acc, r, || val)?;
      if r == 0 || r == self.rows() + 1 {
        cells.push(cell);
      }
    }
    let anchor = cells.pop().unwrap();
    Ok((cells.pop().unwrap(), anchor))
  }

  /// `poly_merged`: assigns the accumulator inside the region that holds the weights (row-major in the
  /// general advice columns), so the gates read weights and accumulator at the same rows by construction.
  /// The anchor is enforced by the anchor selector. Returns the cell at row 0 (rho).
  pub fn assign_in_region(&self, region: &mut Region<'_, F>) -> Result<AssignedCell<F, F>, Error> {
    let (rho, _) = self.assign_accumulator(region)?;
    self.config.selectors.get(&GadgetType::Poly5).unwrap()[2].enable(region, self.rows() + 1)?;
    Ok(rho)
  }

  /// Assigns the accumulator column in a region of its own, with the anchor copy-constrained to `zero`.
  /// Returns the cell at row 0 (rho).
  pub fn assign(&self, mut layouter: impl Layouter<F>, zero: &AssignedCell<F, F>) -> Result<AssignedCell<F, F>, Error> {
    layouter.assign_region(
      || "Artemis Horner",
      |mut region| {
        let (rho, anchor) = self.assign_accumulator(&mut region)?;
        region.constrain_equal(anchor.cell(), zero.cell())?;
        Ok(rho)
      },
    )
  }
}

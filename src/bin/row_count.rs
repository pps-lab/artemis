//! Row count of a model circuit without allocating 2^k columns: runs `configure` and the circuit's
//! floor planner (SimpleFloorPlanner) against an `Assignment` that only records the largest row used
//! per column type, then reports whether it fits the usable rows at `k`.
//!
//! Usage: row_count <model.msgpack> <input.msgpack> <k> <num_cols>   (IPA / Pallas scalar field)
//! Env: NUM_RANDOM, COMMIT_HASH as for time_circuit.
use std::time::Instant;

use halo2_proofs::{
  circuit::{Value},
  halo2curves::pasta::{EqAffine, Fp},
  plonk::{
    Advice, Any, Assigned, Assignment, Challenge, Circuit, Column, ConstraintSystem, Error, FloorPlanner,
    Fixed, Instance, Selector,
  },
};
use zkml::model::ModelCircuit;

#[derive(Default)]
struct RowCounter {
  max_advice: usize,
  max_fixed: usize,
  max_selector: usize,
  advice_assignments: u64,
  /// EVAL_VALUES=1: evaluate the advice values like the prover's witness collection does (synthesis timing).
  eval: bool,
}

impl Assignment<Fp> for RowCounter {
  fn enter_region<NR, N>(&mut self, _: N) where NR: Into<String>, N: FnOnce() -> NR {}
  fn annotate_column<A, AR>(&mut self, _: A, _: Column<Any>) where A: FnOnce() -> AR, AR: Into<String> {}
  fn exit_region(&mut self) {}
  fn enable_selector<A, AR>(&mut self, _: A, _: &Selector, row: usize) -> Result<(), Error>
  where A: FnOnce() -> AR, AR: Into<String> {
    self.max_selector = self.max_selector.max(row);
    Ok(())
  }
  fn query_instance(&self, _: Column<Instance>, _: usize) -> Result<Value<Fp>, Error> {
    Ok(Value::unknown())
  }
  fn assign_advice<V, VR, A, AR>(&mut self, _: A, _: Column<Advice>, row: usize, to: V) -> Result<(), Error>
  where V: FnOnce() -> Value<VR>, VR: Into<Assigned<Fp>>, A: FnOnce() -> AR, AR: Into<String> {
    if self.eval {
      let _ = to().map(|v| v.into());
    }
    self.max_advice = self.max_advice.max(row);
    self.advice_assignments += 1;
    Ok(())
  }
  fn assign_fixed<V, VR, A, AR>(&mut self, _: A, _: Column<Fixed>, row: usize, _: V) -> Result<(), Error>
  where V: FnOnce() -> Value<VR>, VR: Into<Assigned<Fp>>, A: FnOnce() -> AR, AR: Into<String> {
    self.max_fixed = self.max_fixed.max(row);
    Ok(())
  }
  fn copy(&mut self, _: Column<Any>, _: usize, _: Column<Any>, _: usize) -> Result<(), Error> {
    Ok(())
  }
  fn fill_from_row(&mut self, _: Column<Fixed>, _: usize, _: Value<Assigned<Fp>>) -> Result<(), Error> {
    Ok(())
  }
  fn get_challenge(&self, _: Challenge) -> Value<Fp> {
    Value::unknown()
  }
  fn push_namespace<NR, N>(&mut self, _: N) where NR: Into<String>, N: FnOnce() -> NR {}
  fn pop_namespace(&mut self, _: Option<String>) {}
}

fn main() {
  let config_fname = std::env::args().nth(1).expect("config file path");
  let inp_fname = std::env::args().nth(2).expect("input file path");
  let k: usize = std::env::args().nth(3).expect("k").parse().unwrap();
  let cols: usize = std::env::args().nth(4).expect("num cols").parse().unwrap();
  let t = Instant::now();
  let circuit = ModelCircuit::<EqAffine>::generate_from_file(&config_fname, &inp_fname, false, 0, k, cols, false, false);
  let mut cs = ConstraintSystem::<Fp>::default();
  let config = <ModelCircuit<EqAffine> as Circuit<Fp>>::configure(&mut cs);
  let mut rc = RowCounter { eval: std::env::var("EVAL_VALUES").is_ok(), ..Default::default() };
  <ModelCircuit<EqAffine> as Circuit<Fp>>::FloorPlanner::synthesize(&mut rc, &circuit, config, cs.constants().clone())
    .expect("synthesize");
  let usable = (1usize << k) - (cs.blinding_factors() + 1);
  let max_row = rc.max_advice.max(rc.max_fixed).max(rc.max_selector);
  println!(
    "k={} usable_rows={} max_advice_row={} max_fixed_row={} max_selector_row={} advice_assignments={} blinding={} degree={} fixed_cols={} synth_time={:?}",
    k, usable, rc.max_advice, rc.max_fixed, rc.max_selector, rc.advice_assignments, cs.blinding_factors(), cs.degree(),
    cs.num_fixed_columns(), t.elapsed()
  );
  println!("FITS: {}", max_row < usable);
}

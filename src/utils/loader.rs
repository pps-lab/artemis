use std::{fs::File, io::BufReader};

use serde_derive::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TensorMsgpack {
  pub idx: i64,
  pub shape: Vec<i64>,
  pub data: Vec<i64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LayerMsgpack {
  pub layer_type: String,
  pub params: Vec<i64>,
  pub inp_idxes: Vec<i64>,
  pub inp_shapes: Vec<Vec<i64>>,
  pub out_idxes: Vec<i64>,
  pub out_shapes: Vec<Vec<i64>>,
  pub mask: Vec<i64>,
  pub implementation: Option<i64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelMsgpack {
  pub global_sf: i64,
  pub k: i64,
  pub num_cols: i64,
  pub inp_idxes: Vec<i64>,
  pub out_idxes: Vec<i64>,
  pub tensors: Vec<TensorMsgpack>,
  pub layers: Vec<LayerMsgpack>,
  pub use_selectors: Option<bool>,
  pub commit_before: Option<Vec<Vec<i64>>>,
  pub commit_after: Option<Vec<Vec<i64>>>,
  pub bits_per_elem: Option<i64>, // Specifically for packing for the commitments
  pub num_random: Option<i64>,
}

pub fn load_config_msgpack(config_path: &str, witness_column: bool) -> ModelMsgpack {
  let mut model: ModelMsgpack = {
    let file = File::open(config_path).unwrap();
    let mut reader = BufReader::new(file);
    rmp_serde::from_read(&mut reader).unwrap()
  };
  model
}

pub fn load_model_msgpack(config_path: &str, inp_path: &str, witness_column: bool) -> ModelMsgpack {
  let mut model = load_config_msgpack(config_path, witness_column);
  let inp: Vec<TensorMsgpack> = {
    let file = File::open(inp_path).unwrap();
    let mut reader = BufReader::new(file);
    rmp_serde::from_read(&mut reader).unwrap()
  };
  for tensor in inp {
    model.tensors.push(tensor);
  }

  // Default to using selectors, commit if use_selectors is not specified
  if model.use_selectors.is_none() {
    model.use_selectors = Some(true)
  };
  if model.commit_before.is_none() {
    model.commit_before = Some(vec![])
  };
  if model.commit_after.is_none() {
    model.commit_after = Some(vec![])
  };
  if model.bits_per_elem.is_none() {
    model.bits_per_elem = Some(model.k)
  };
  if model.num_random.is_none() {
    model.num_random = Some(20001)
  };
  // `NUM_RANDOM` raises the number of random constants (the FC layers need one per input
  // feature; gpt2_p.msgpack was generated with 1024, GPT-2's FC layers need 2304).
  if let Some(n) = std::env::var("NUM_RANDOM").ok().and_then(|v| v.parse::<i64>().ok()) {
    if n > model.num_random.unwrap() {
      println!("NUM_RANDOM: num_random {} -> {}", model.num_random.unwrap(), n);
      model.num_random = Some(n);
    }
  };

  model
}

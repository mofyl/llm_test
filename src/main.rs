use candle_core::{Device, Error, Result, Tensor};

use candle_nn::{Module, VarBuilder, VarMap, embedding, var_builder};
use tokenizers::tokenizer::Tokenizer;

use crate::utils::file;
mod chapter2;
mod utils;

// fn main() -> Result<()> {
//     let tokenizer =
//         Tokenizer::from_file("src/assets/tokenizer.json").map_err(|e| Error::msg(e.to_string()))?;
//     let text = "Hello, world!";
//     let tokens = tokenizer
//         .encode(text, true)
//         .map_err(|e| Error::msg(e.to_string()))?;
//     println!("tokens: {:?}", tokens.get_ids());
//     Ok(())
// }

fn main() -> Result<()> {
    // let file_content = file::get_mnbvc_file("src/assets/mnbvc.jsonl");
    // println!("file_content: {}", file_content);
    // Ok(())

    let device = Device::Cpu;

    let tokenizer =
        Tokenizer::from_file("src/assets/tokenizer.json").map_err(|e| Error::msg(e.to_string()))?;

    let vocab_size = tokenizer.get_vocab_size(true);

    let encoding = tokenizer
        .encode("你好啊，吃饭了吗", true)
        .map_err(|e| Error::msg(e.to_string()))?;
    // 获取 文本在 词表中的 id
    let token_ids = encoding.get_ids();

    println!("tokens: {:?}", token_ids);

    let var_map = VarMap::new();
    let vb = VarBuilder::from_varmap(&var_map, candle_core::DType::F32, &device);
    // 构造一个 输出层为 (vocab_size , 768)的 embedding 层
    let embedd_layer = embedding(vocab_size, 768, vb.pp("embedding"))?;

    // 构造一个 词表 id 的 tensor , 1 * len(token_ids)
    let token_id_tensor = Tensor::new(token_ids, &device)?;
    // 计算 最终的 tensor，
    let embeded = embedd_layer.forward(&token_id_tensor)?;

    println!("embeded: {:?}", embeded);

    Ok(())
}

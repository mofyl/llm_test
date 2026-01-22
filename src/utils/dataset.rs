use candle_core::{Device, Error, IndexOp, Result, Shape, Tensor, Var};
use candle_nn::{Init, Linear, Module, Optimizer, SGD, VarBuilder, VarMap, linear, loss, ops};
use rand::seq::SliceRandom;

pub trait Dataset {
    fn len(&self) -> Result<usize>;
    fn get_batch(&self, start: usize, end: usize) -> Result<(Tensor, Tensor)>;
    fn shuffle(&mut self) -> Result<()>;
}

#[macro_export]
macro_rules! impl_dataset {
    ($t:ty) => {
        impl Dataset for $t {
            fn len(&self) -> Result<usize> {
                Ok(self.input_ids.dim(0)?)
            }
            fn get_batch(&self, start: usize, end: usize) -> Result<(Tensor, Tensor)> {
                let inputs = self.input_ids.narrow(0, start, end - start)?;
                let targets = self.target_ids.narrow(0, start, end - start)?;
                Ok((inputs, targets))
            }
            fn shuffle(&mut self) -> Result<()> {
                let len = self.len()?;
                let mut idx: Vec<u32> = (0..len).map(|i| i as u32).collect();
                let mut rng = rand::rng();
                idx.shuffle(&mut rng);
                let idx_tensor = Tensor::from_vec(idx, (len,), self.input_ids.device())?;
                self.input_ids = self.input_ids.index_select(&idx_tensor, 0)?;
                self.target_ids = self.target_ids.index_select(&idx_tensor, 0)?;
                Ok(())
            }
        }
    };
}

pub struct TokenDataset {
    input_ids: Tensor,
    target_ids: Tensor,
}

impl TokenDataset {
    pub fn new(
        txt: String,
        tokenizer: &tokenizers::Tokenizer,
        seq_len: usize, // 样本 token 数量
        stride: usize,  // 步长
        device: &Device,
    ) -> Result<Self> {
        let encoded = tokenizer
            .encode(txt, true)
            .map_err(|e| Error::msg(e.to_string()))?;

        let token_ids = encoded.get_ids();
        let token_len = token_ids.len();

        if token_len < seq_len {
            return Err(Error::msg(format!(
                "文本太短: {} tokens，至少需要 {} tokens",
                token_len,
                seq_len + 1
            )));
        }

        let mut input_vec = Vec::new();
        let mut output_vec = Vec::new();

        let max_token_idx = token_len - seq_len; // 最后的 token_ index
        // 如果 token_len 不能整除 stride。那么不能整除的部分 会被丢弃
        for i in (0..max_token_idx).step_by(stride) {
            input_vec.extend_from_slice(&token_ids[i..i + seq_len]);
            output_vec.extend_from_slice(&token_ids[i + 1..i + seq_len + 1]);
        }

        let bs = input_vec.len() / seq_len;
        let input_tensor = Tensor::from_vec(input_vec, (bs, seq_len), &device)?;
        let output_tensor = Tensor::from_vec(output_vec, (bs, seq_len), &device)?;
        println!("input_tensor {:?}", input_tensor);
        println!("output_tensor {:?}", output_tensor);
        Ok(Self {
            input_ids: input_tensor,
            target_ids: output_tensor,
        })
    }
}

pub struct DemoDataset {
    input_ids: Tensor,
    target_ids: Tensor,
}

impl DemoDataset {
    pub fn new(input: Tensor, output: Tensor) -> Self {
        Self {
            input_ids: input,
            target_ids: output,
        }
    }
}

impl_dataset!(DemoDataset);
impl_dataset!(TokenDataset);
// impl Dataset for DemoDataset {
//     fn len(&self) -> Result<usize> {
//         self.input.dim(0)
//     }

//     fn get_batch(&self, start: usize, end: usize) -> Result<(Tensor, Tensor)> {
//         let input_idx = self.input.narrow(0, start, end - start)?;
//         let output_idx = self.output.narrow(0, start, end - start)?;

//         Ok((input_idx, output_idx))
//     }

//     fn shuffle(&mut self) -> Result<()> {
//         let len = self.len()?;

//         let mut indeces = (0..len).map(|i| i as u32).collect::<Vec<u32>>();

//         let mut rng = rand::rng();

//         indeces.shuffle(&mut rng);
//         // 这里是去创建一个一维的张量
//         let indeces_tensor = Tensor::from_vec(indeces, len, self.input.device())?;

//         self.input = self.input.index_select(&indeces_tensor, 0)?;
//         self.output = self.output.index_select(&indeces_tensor, 0)?;

//         Ok(())
//     }
// }

pub struct DataLoader<'a> {
    dataset: Box<dyn Dataset + 'a>,
    batch_size: usize,
    current_index: usize,
    shuffle: bool,
}

impl<'a> DataLoader<'a> {
    pub fn new<D: Dataset + 'a>(dataset: D, batch_size: usize, shuffle: bool) -> Self {
        Self {
            dataset: Box::new(dataset),
            batch_size,
            current_index: 0,
            shuffle,
        }
    }

    pub fn reset(&mut self) -> Result<()> {
        self.current_index = 0;

        if self.shuffle {
            self.dataset.shuffle()?;
        }

        Ok(())
    }
}

impl<'a> Iterator for DataLoader<'a> {
    type Item = Result<(Tensor, Tensor)>;

    fn next(&mut self) -> Option<Self::Item> {
        let len = self.dataset.len().ok()?;

        let start = self.current_index * self.batch_size;
        let end = std::cmp::min(start + self.batch_size, len);

        if start >= len {
            return None;
        }
        let batch = self.dataset.get_batch(start, end).ok()?;
        self.current_index += 1;

        Some(Ok(batch))
    }
}

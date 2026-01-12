use candle_core::{Device, IndexOp, Result, Shape, Tensor, Var};
use candle_nn::{Init, Linear, Module, Optimizer, SGD, VarBuilder, VarMap, linear, loss, ops};
use rand::seq::SliceRandom;

pub trait Dataset {
    fn len(&self) -> Result<usize>;
    fn get_batch(&self, start: usize, end: usize) -> Result<(Tensor, Tensor)>;
    fn shuffle(&mut self) -> Result<()>;
}

pub struct DemoDataset {
    input: Tensor,
    output: Tensor,
}

impl DemoDataset {
    pub fn new(input: Tensor, output: Tensor) -> Self {
        Self { input, output }
    }
}

impl Dataset for DemoDataset {
    fn len(&self) -> Result<usize> {
        self.input.dim(0)
    }

    fn get_batch(&self, start: usize, end: usize) -> Result<(Tensor, Tensor)> {
        let input_idx = self.input.narrow(0, start, end - start)?;
        let output_idx = self.output.narrow(0, start, end - start)?;

        Ok((input_idx, output_idx))
    }

    fn shuffle(&mut self) -> Result<()> {
        let len = self.len()?;

        let mut indeces = (0..len).map(|i| i as u32).collect::<Vec<u32>>();

        let mut rng = rand::rng();

        indeces.shuffle(&mut rng);
        // 这里是去创建一个一维的张量
        let indeces_tensor = Tensor::from_vec(indeces, len, self.input.device())?;

        self.input = self.input.index_select(&indeces_tensor, 0)?;
        self.output = self.output.index_select(&indeces_tensor, 0)?;

        Ok(())
    }
}

pub struct DataLoader {
    dataset: Box<dyn Dataset>,
    batch_size: usize,
    current_index: usize,
    shuffle: bool,
}

impl DataLoader {
    pub fn new(dataset: Box<dyn Dataset>, batch_size: usize, shuffle: bool) -> Self {
        Self {
            dataset,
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

impl Iterator for DataLoader {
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

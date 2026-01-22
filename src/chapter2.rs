use candle_core::{Device, IndexOp, Result, Shape, Tensor, Var};
use candle_nn::{Init, Linear, Module, Optimizer, SGD, VarBuilder, VarMap, linear, loss, ops};

use crate::utils::dataset;
struct SimpleModel {
    line1: Linear,
    line2: Linear,
    line3: Linear,
}

impl SimpleModel {
    fn new(
        var_builder: VarBuilder,
        in_dim: usize,
        hidden_dim: usize,
        out_dim: usize,
    ) -> Result<Self> {
        // line1.weight
        let line1 = linear(in_dim, hidden_dim, var_builder.pp("line1"))?;
        // line2.weight
        let line2 = linear(hidden_dim, hidden_dim, var_builder.pp("line2"))?;
        // line3.weight
        let line3 = linear(hidden_dim, out_dim, var_builder.pp("line3"))?;

        Ok(Self {
            line1,
            line2,
            line3,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = self.line1.forward(x)?;
        let x = x.silu()?;
        let x = self.line2.forward(&x)?;
        let x = x.silu()?;
        let x = self.line3.forward(&x)?;
        Ok(x)
    }
}

#[cfg(test)]
mod test {

    use super::*;

    #[test]
    fn test_argmax() -> candle_core::Result<()> {
        let device = Device::Cpu;
        let tensor = Tensor::rand(0.0f32, 1.0, (2, 3), &device)?;
        println!("tensor: {}", tensor);

        let label = tensor.argmax(1)?;
        println!("label: {}", label);

        Ok(())
    }

    #[test]
    fn test_index_select() -> candle_core::Result<()> {
        let device = Device::Cpu;
        let ids = Tensor::new(&[0u32, 2u32, 1u32], &device)?;
        let t = Tensor::arange(0f32, 12f32, &device)?.reshape((4, 3))?;

        println!("t: {}", t);

        let hs = t.index_select(&ids, 1)?;
        println!("hs: {}", hs);
        Ok(())
    }
}

fn train() -> candle_core::Result<()> {
    let device = Device::Cpu;

    // let tensor1 = Tensor::randn(0.0, 1.0, (2, 4, 5), &device)?;
    // let tensor2 = Tensor::randn(0.0, 1.0, (4, 3), &device)?;

    // // let tensor3 = tensor1.matmul(&tensor2)?;
    // println!("{}", tensor2);
    // let tensor2 = tensor1.narrow(1, 2, 2)?;
    // println!("{}", tensor2);

    // let grad = tensor3.backward()?;

    // let grad1 = grad.get(&tensor1).expect("test");

    // let mut var_map = VarMap::new();

    // {
    //     let zero_var = Var::zeros((2, 4), candle_core::DType::F32, &device)?;
    //     var_map
    //         .data()
    //         .lock()
    //         .unwrap()
    //         .insert("var1".to_string(), zero_var);
    // }
    // var_map.load("test.safetensors")?;
    // // print_var_map(&var_map);

    // let var_builder = VarBuilder::from_varmap(&var_map, candle_core::DType::F32, &device);

    // let wight = var_builder.get_with_hints(
    //     (2, 4),
    //     "wight",
    //     Init::Randn {
    //         mean: 0.0,
    //         stdev: 1.0,
    //     },
    // )?;

    // // print_var_map(&var_map);

    // let bias = var_builder.get((1, 4), "bias")?;

    // print_var_map(&var_map);

    // let var = Var::randn(0.0f32, 1.0, (2,4), &device)?;

    // {
    //     var_map.data().lock().unwrap().insert("var1".to_string(), var);
    // }
    // let var_builder =   VarBuilder::from_varmap(&var_map , candle_core::DType::F32 , &device);

    // var_builder.get(s, name)

    // let shape = Shape::from((2, 4, 5));

    // println!("dims : {:?}", shape.dims());
    // println!("rank : {:?}", shape.rank());
    // println!("dim(0) : {:?}", shape.dim(0));
    // print_var_map(&var_map);

    // var_map.save("test.safetensors")?;

    // var_map.load("test.safetensors")?;

    //    let tensor    = Tensor::new(1u32 , &device)?;
    // println!("Tensor: {:?}", tensor);
    //    let tensor1=  Tensor::rand(0.0f32, 1.0, (2,4), &device)?;
    //    let tensor2=  Tensor::rand(0.0f32, 1.0, (4,3), &device)?;

    // let tensor3 = tensor1.matmul(&tensor2)?;
    // println!("{}", tensor3);

    // 索引相关操作

    // let tensor3 = Tensor::rand(0.0f32, 1.0, (5,4,3), &device)?;

    // println!("tensor3 : {}", tensor3);

    // println!("============");

    // let sub_tensor = tensor3.i(..2)?;
    // println!("{}", sub_tensor);
    // let sub_tensor = tensor3.i((1 , ..2))?;
    // println!("{}", sub_tensor);

    // let sub_tensor = tensor3.narrow(1 , 1 , 2)?;
    // println!("{}", sub_tensor);

    // let sub_tensor = tensor3.get_on_dim(2 , 0)?;
    // println!("{}", sub_tensor);

    // var 相关

    //     let tensor1=  Tensor::rand(0.0f32, 1.0, (2,4), &device)?;
    //     let tensor2=  Tensor::rand(0.0f32, 1.0, (4,3), &device)?;

    //     let tensor3 = tensor1.matmul(&tensor2)?;
    //     let back = tensor3.backward()?;
    //    let grad = back.get(&tensor1).expect("grad is none");
    //     // let tensor1=  Tensor::rand(0.0f32, 1.0, (2,1), &device)?;
    //     // let tensor2=  Tensor::rand(0.0f32, 1.0, (4,3), &device)?;

    let mut var_map = VarMap::new();

    let var_builder = VarBuilder::from_varmap(&var_map, candle_core::DType::F32, &device);

    let model = SimpleModel::new(var_builder, 2, 20, 2)?;

    let x_vec = vec![-1.2f32, 3.1, -0.9, 2.9, -0.5, 2.6, 2.3, -1.1, 2.7, -1.5];
    let x_train = Tensor::from_vec(x_vec, (5, 2), &device)?;
    // 第一组数据
    let y_vec = vec![0u32, 0, 0, 1, 1];
    let y_train = Tensor::from_vec(y_vec, 5, &device)?;
    // 第二组数据
    let x_val = Tensor::from_vec(vec![-0.8f32, 2.8, 2.6, -1.6], (2, 2), &device)?;
    let y_val = Tensor::from_vec(vec![0u32, 1], (2,), &device)?;

    let train_dataset = dataset::DemoDataset::new(x_train, y_train);
    let val_dataset = dataset::DemoDataset::new(x_val, y_val);

    let mut train_data_loader = dataset::DataLoader::new(train_dataset, 2, true);

    let mut val_data_loader = dataset::DataLoader::new(val_dataset, 2, true);

    // let mut sgd = SGD::new(var_map.all_vars(), 0.01)?;

    // let epochs = 3;
    // // 训练过程
    // for epoch in 0..epochs {
    //     train_data_loader.reset()?;
    //     val_data_loader.reset()?;

    //     for batch in &mut train_data_loader {
    //         let (x_, y_) = batch?;

    //         let predict = model.forward(&x_)?;
    //         // 交叉熵损失函数，适用于只有两个类别的分类问题
    //         let loss_ = loss::cross_entropy(&predict, &y_)?;

    //         sgd.backward_step(&loss_)?;

    //         // println!("epoch : {} , train loss : {}", epoch, loss_);
    //     }

    //     for batch in &mut val_data_loader {
    //         let (x_, y_) = batch?;

    //         let predict = model.forward(&x_)?;

    //         let loss_ = loss::cross_entropy(&predict, &y_)?;
    //         sgd.backward_step(&loss_)?;

    //         // println!("val data loader epoch : {} , train loss : {}", epoch, loss_);
    //     }
    // }

    // train_data_loader.reset()?;
    // val_data_loader.reset()?;

    // for batch in &mut train_data_loader {
    //     let (x_, y_) = batch?;

    //     let predict = model.forward(&x_)?;

    //     // let softmax = ops::softmax(&predict, 1)?;

    //     // let label = softmax.argmax(1)?;

    //     let label = predict.argmax(1)?;

    //     println!("init train label: {}", label);

    //     println!("target : {}", y_);

    //     let acc = label
    //         .eq(&y_)?
    //         .sum(0)?
    //         .to_dtype(candle_core::DType::F32)?
    //         .affine(1.0 / (x_.dim(0)? as f64), 0.0)?;

    //     println!("init train accuracy : {}", acc);
    // }

    // for batch in &mut val_data_loader {
    //     let (x_, y_) = batch?;

    //     let predict = model.forward(&x_)?;

    //     let softmax = ops::softmax(&predict, 1)?;
    //     let label = softmax.argmax(1)?;

    //     println!("init val train label: {}", label);

    //     println!("val target : {}", y_);
    // }

    // var_map.save("model.safetensors")?;

    // println!("==================");

    var_map.load("model.safetensors")?;

    train_data_loader.reset()?;
    val_data_loader.reset()?;
    for batch in &mut train_data_loader {
        let (x_, y_) = batch?;

        let predict = model.forward(&x_)?;

        // let softmax = ops::softmax(&predict, 1)?;

        // let label = softmax.argmax(1)?;
        println!("predict: {}", predict);

        let label = predict.argmax(1)?;

        println!("train label: {}", label);

        println!("target : {}", y_);

        let acc = label
            .eq(&y_)?
            .sum(0)?
            .to_dtype(candle_core::DType::F32)?
            .affine(1.0 / (x_.dim(0)? as f64), 0.0)?;

        println!("train accuracy : {}", acc);
    }

    // for batch in &mut val_data_loader {
    //     let (x_, y_) = batch?;

    //     let predict = model.forward(&x_)?;

    //     let softmax = ops::softmax(&predict, 1)?;
    //     let label = softmax.argmax(1)?;

    //     println!("val train label: {}", label);

    //     println!("val target : {}", y_);
    // }

    Ok(())
}

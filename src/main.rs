use core::f32;
use std::{collections::HashMap, fmt::format};

use candle_core::{D, Device, Error, IndexOp, Result, Tensor};

use candle_nn::{
    Linear, Module, VarBuilder, VarMap, embedding, linear, linear_no_bias, ops, seq, var_builder,
};
use tokenizers::tokenizer::Tokenizer;

use crate::utils::{
    dataset::{DataLoader, DemoDataset, TokenDataset},
    file::{self, get_mnbvc_file},
};
mod chapter2;
mod utils;

// sin cos 位置编码
pub struct SinCosPosEmbedding {
    pub pos_embedding: Tensor,
}

impl SinCosPosEmbedding {
    pub fn new(seq_len: usize, hidden_dim: usize, device: &Device) -> Result<Self> {
        //
        assert_eq!(hidden_dim % 2, 0, "hidden_dim must be even");

        // let mut pos_embedding_vec = Vec::new();

        // let pos_vec: Vec<f32> = (0..seq_len).map(|i| i as f32).collect();
        // let hidden_dim_vec: Vec<f32> = (0..hidden_dim)
        //     .step_by(2)
        //     .map(|i| 1.0_f32 / 10000.0_f32.powf(i as f32 / hidden_dim as f32))
        //     .collect();

        // for pos in (0..seq_len) {
        //     for i in (0..hidden_dim).step_by(2) {
        //         /*
        //             PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
        //             PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
        //             可以看到公式为 偶数位置使用sin。奇数位置使用cos
        //             那么我们这里是 step_by 2 ，每次跳2个位置。
        //             我们统一把这个位置的sin，cos 都算出来。
        //             然后写入数组的时候 偶数位置 使用sin，奇数位置使用cos。
        //         */
        //         let pos_i = pos as f32 / 10000.0_f32.powf(i as f32 / hidden_dim as f32);

        //         let sin = pos_i.sin();
        //         let cos = pos_i.cos();
        //         // 偶数位置 使用sin，奇数位置使用cos
        //         pos_embedding_vec.push(sin);
        //         pos_embedding_vec.push(cos);
        //     }
        // }
        // // 最后进行组合
        // let pos_embedding = Tensor::from_vec(pos_embedding_vec, (seq_len, hidden_dim), device)?;

        let positions = Tensor::arange(0f32, seq_len as f32, &device)?.reshape((seq_len, 1))?;

        let hidden_dim_vec: Vec<f32> = (0..hidden_dim)
            .step_by(2)
            .map(|i| 1.0 / 10000.0_f32.powf(i as f32 / hidden_dim as f32))
            .collect();

        let hidden = Tensor::from_vec(hidden_dim_vec, (1, hidden_dim / 2), &device)?;

        let angles = positions.broadcast_mul(&hidden)?;

        let sin = angles.sin()?;
        let cos = angles.cos()?;
        // [seq_len , hidden_dim / 2 , 2]
        let pos_embedding = Tensor::stack(&[sin, cos], D::Minus1)?.flatten(D::Minus2, D::Minus1)?;
        // seq_len * hidden_dim
        Ok(Self { pos_embedding })
    }
}

pub struct RoPE {
    sin: Tensor,
    cos: Tensor,
}

impl RoPE {
    fn new(seq_len: usize, embedding_dim: usize, device: &Device) -> Result<Self> {
        assert_eq!(embedding_dim % 2, 0, "hidden_dim must be even");

        let mut angle = Vec::new();
        /*
            10000^(2i/d_model)
        */
        for pos in (0..seq_len) {
            for i in (0..embedding_dim).step_by(2) {
                let pos_i = pos as f32 / 10000.0_f32.powf(i as f32 / embedding_dim as f32);
                angle.extend_from_slice(&[pos_i, pos_i]);
            }
        }
        let angle_tensor = Tensor::from_vec(angle, (seq_len, embedding_dim), device)?;
        let sin = angle_tensor.sin()?;
        let cos = angle_tensor.cos()?;

        Ok(Self { sin, cos })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x_cos = x.broadcast_mul(&self.cos)?;

        /*
            将 q 的奇数位 和 偶数位 做替换，然后把 奇数位乘以 -1 。 然后 和 sin 做  broadcast_mul
            假设 x 的维度为 [bs , seq_len , embedding_dim]
        */
        let x_dims = x.dims();
        let mut new_dims = x_dims.to_vec();
        new_dims[x_dims.len() - 1] = x_dims[x_dims.len() - 1] / 2;

        new_dims.push(2);

        let x_reshape = x.reshape(new_dims)?; // [bs , seq_len , embedding_dim / 2 , 2]

        let x1 = x_reshape.narrow(D::Minus1, 0, 1)?; // [bs , seq_len , embedding_dim / 2 , 1]
        let x2 = x_reshape.narrow(D::Minus1, 1, 1)?; // [bs , seq_len , embedding_dim / 2 , 1]

        let x2 = x2.affine(-1.0, 0.0)?;

        let rotate_stack_x = Tensor::stack(&[x2, x1], D::Minus1)?; // [bs , seq_len , embedding_dim / 2 , 1 , 2]

        let x_faltten = rotate_stack_x.flatten(D::Minus(3), D::Minus1)?; // [bs , seq_len , embedding_dim ]

        let x_sin = x_faltten.broadcast_mul(&self.sin)?;

        x_cos.add(&x_sin)
    }

    fn apply(&self, x: &Tensor, pos_idx: usize) -> Result<Tensor> {
        let (_, _, seq_len, head_dim) = x.dims4()?;

        let cos = self.cos.narrow(0, pos_idx, seq_len)?;
        let sin = self.sin.narrow(0, pos_idx, seq_len)?;

        let x_cos = x.broadcast_mul(&cos)?;

        let x_dims = x.dims();
        let mut dim_vec = x_dims.to_vec();
        dim_vec[x_dims.len() - 1] = x_dims[x_dims.len() - 1] / 2;

        dim_vec.push(2); // (bs , seq_len , embedding_dim / 2 , 2)

        let x_reshape = x.reshape(dim_vec)?;

        // let half_dim = head_dim / 2;

        let x1 = x_reshape.narrow(D::Minus1, 0, 1)?; // (bs , seq_len , embedding_dim / 2 , 1)
        let x2 = x_reshape.narrow(D::Minus1, 1, 1)?; // (bs , seq_len , embedding_dim / 2 , 1)

        let x2 = x2.affine(-1.0, 0.0)?;

        let rotate_stack_x = Tensor::stack(&[&x2, &x1], D::Minus1)?; // (bs , seq_len , embedding_dim / 2 , 1 ,2)
        let x_flatten = rotate_stack_x.flatten(D::Minus(3), D::Minus1)?;

        let x_sin = x_flatten.broadcast_mul(&sin)?;

        x_cos.add(&x_sin)
    }
}

pub struct DotProductAttention {
    w_q: Linear,
    w_k: Linear,
    w_v: Linear,

    d_sqrt: Tensor, // 这里本来是 一个
}

pub fn fillmask(mask: &Tensor, on_true: &Tensor, on_false: f32) -> Result<Tensor> {
    let (mask_seq_len, _) = mask.dims2()?;

    let (_, _, seq_len, _) = on_true.dims4()?;

    assert!(
        mask_seq_len >= seq_len,
        "mask seq len need more than seq len"
    );

    let mask = mask.i((..seq_len, ..seq_len))?;

    let on_true_shape = on_true.shape();

    let mask = mask.broadcast_as(on_true_shape)?;
    let on_false = Tensor::new(on_false, on_true.device())?.broadcast_as(on_true_shape)?;
    let filled = mask.where_cond(on_true, &on_false)?;

    Ok(filled)
}

impl DotProductAttention {
    pub fn new(vb: VarBuilder, in_dim: usize, out_dim: usize, device: &Device) -> Result<Self> {
        let w_q = linear_no_bias(in_dim, out_dim, vb.pp("w_q"))?;
        let w_k = linear_no_bias(in_dim, out_dim, vb.pp("w_k"))?;
        let w_v = linear_no_bias(in_dim, out_dim, vb.pp("w_v"))?;

        let d_sqrt = 1.0 / (out_dim as f32).sqrt();

        let d_sqrt = Tensor::new(d_sqrt, device)?;

        Ok(Self {
            w_q,
            w_k,
            w_v,
            d_sqrt,
        })
    }
    // 假设 x ： (bs , seq_len , embedding_dim)
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        /*
            假设 x: (bs , seq_len , embedding_dim)
            w_q,w_k,w_v : in_dim embedding_dim , out_dim : x
        */
        let q = self.w_q.forward(x)?; // (bs , seq_len , x)
        let k = self.w_k.forward(x)?; // (bs , seq_len , x)
        let v = self.w_v.forward(x)?; // (bs , seq_len , x)

        let atttion_score = q.matmul(&k.t()?)?; // (bs , seq_len , seq_len)

        let atttion_score = atttion_score.broadcast_mul(&self.d_sqrt)?; // (bs , seq_len , seq_len)

        let softmax = ops::softmax(&atttion_score, D::Minus1)?; // (bs , seq_len , seq_len)

        Ok(softmax.matmul(&v)?) // (bs , seq_len , x)
    }

    pub fn forward_with_mash(&self, x: &Tensor) -> Result<Tensor> {
        let (_, seq_len, _) = x.dims3()?;

        let q = self.w_q.forward(x)?; // (bs , seq_len , x)
        let k = self.w_k.forward(x)?; // (bs , seq_len , x)
        let v = self.w_v.forward(x)?; // (bs , seq_len , x)

        let atttion_score = q.matmul(&k.t()?)?; // (bs , seq_len , seq_len)

        // 对这个 score 加mask
        // 这里创建一个 三角矩阵
        let mask = Tensor::tril2(seq_len, candle_core::DType::U32, x.device())?;
        // 填充三角矩阵， 1 的位置 使用atttion_score 中的元素填充， 0 的位置使用 NEG_INFINITY 来填充
        let filled = fillmask(&mask, &atttion_score, f32::NEG_INFINITY)?;

        let atttion_score = filled.broadcast_mul(&self.d_sqrt)?; // (bs , seq_len , seq_len)

        let softmax = ops::softmax(&atttion_score, D::Minus1)?; // (bs , seq_len , seq_len)

        Ok(softmax.matmul(&v)?) // (bs , seq_len , x)
    }
}

pub struct SharedBuffer {
    buffer: HashMap<String, (Tensor, RoPE)>,
}

impl SharedBuffer {
    pub fn new() -> Self {
        Self {
            buffer: HashMap::new(),
        }
    }

    pub fn get(&mut self, seq_len: usize, dim: usize, device: &Device) -> Result<&(Tensor, RoPE)> {
        let key = format!("{}-{}", seq_len, dim);
        let key_str: &str = key.as_str();
        if !self.buffer.contains_key(key_str) {
            let mask = Tensor::tril2(seq_len, candle_core::DType::U32, device)?;
            let rope = RoPE::new(seq_len, dim, device)?;
            self.buffer.insert(key.clone(), (mask, rope));
        }

        let res = self
            .buffer
            .get(key_str)
            .ok_or(Error::Msg("get mask and rope".to_string()))?;

        Ok(res)
    }
}

// 输入维度  (bs , seq_len , embedding_dim)
// 增加多头 (bs , seq_len , nhead , embedding_dim / nhead)  使用  head_dim 代替  embedding_dim / nhead
// 这里每个head 的数据是独立的每个头 需要处理当前head 全部的 (seq_len , embedding_dim)
// 转置为 ： (bs , n_head , seq_len , head_dim) -> 经过 linear ， softmax 后 ：  (bs , n_head , seq_len , seq_len)
// 经过 matmul 后 (bs , n_head , seq_len , head_dim)
// 最后要 将 多头的结果 合并 ： (bs  , seq_len , head_dim) 。
// 由于上面只是简单的融合在了一起。所以这里让这个结果 经过 一个线性层， 是为了让多头的数据 更好的融合
pub struct MultiHeadAttention {
    w_q: Linear,
    w_k: Linear,
    w_v: Linear,

    out_proj: Linear,

    n_head: usize,   // 表示多少个头
    head_dim: usize, // 表示每个头的维度
    out_dim: usize,

    d_sqrt: Tensor,
}

impl MultiHeadAttention {
    pub fn new(
        vb: VarBuilder,
        n_head: usize,
        in_dim: usize,
        out_dim: usize,
        device: &Device,
    ) -> Result<Self> {
        let w_q = linear_no_bias(in_dim, out_dim, vb.pp("w_q"))?;
        let w_k = linear_no_bias(in_dim, out_dim, vb.pp("w_k"))?;
        let w_v = linear_no_bias(in_dim, out_dim, vb.pp("w_v"))?;

        let out_proj = linear(out_dim, out_dim, vb.pp("out_proj"))?;

        let head_dim = out_dim / n_head;

        let d_sqrt = 1.0 / (head_dim as f32).sqrt();
        let d_sqrt = Tensor::new(d_sqrt, device)?;

        Ok(Self {
            w_q,
            w_k,
            w_v,
            out_proj,
            n_head,
            head_dim,
            out_dim,
            d_sqrt,
        })
    }

    pub fn forward(&self, x: &Tensor, mask: bool) -> Result<Tensor> {
        let (bs, seq_len, _) = x.dims3()?;
        // (bs ,n_head ,  seq_len , head_dim)

        let q = self
            .w_q
            .forward(x)?
            .reshape((bs, seq_len, self.n_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let k = self
            .w_k
            .forward(x)?
            .reshape((bs, seq_len, self.n_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let v = self
            .w_v
            .forward(x)?
            .reshape((bs, seq_len, self.n_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let rope = RoPE::new(seq_len, self.head_dim, x.device())?;
        let q = rope.forward(&q)?;
        let k = rope.forward(&k)?;

        let mut atten_score = q.matmul(&k.t()?)?; // (bs , n_head , seq_len , seq_len)

        if mask {
            let mask = Tensor::tril2(seq_len, candle_core::DType::U32, x.device())?;
            atten_score = fillmask(&mask, &atten_score, f32::NEG_INFINITY)?;
        }

        let atten_score = atten_score.broadcast_mul(&self.d_sqrt)?; // (bs , n_head , seq_len , seq_len)
        println!("atten_score {:?}", atten_score);
        let softmax = ops::softmax(&atten_score, D::Minus1)?; // (bs , n_head , seq_len , seq_len)

        let atten_wegiht = softmax.matmul(&v)?; // // (bs , n_head , seq_len , head_dim)
        println!("atten_wegiht {:?}", atten_wegiht);
        // 融合多头
        let atten_wegiht = atten_wegiht
            .transpose(1, 2)?
            .reshape((bs, seq_len, self.out_dim))?;

        self.out_proj.forward(&atten_wegiht)
    }

    pub fn forward_with_buffer(
        &self,
        x: &Tensor,
        need_mask: bool,
        buffer: &mut SharedBuffer,
    ) -> Result<Tensor> {
        let (bs, seq_len, _) = x.dims3()?;
        // (bs ,n_head ,  seq_len , head_dim)

        let q = self
            .w_q
            .forward(x)?
            .reshape((bs, seq_len, self.n_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let k = self
            .w_k
            .forward(x)?
            .reshape((bs, seq_len, self.n_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let v = self
            .w_v
            .forward(x)?
            .reshape((bs, seq_len, self.n_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let (mask, rope) = buffer.get(seq_len, self.head_dim, x.device())?;

        let q = rope.forward(&q)?;
        let k = rope.forward(&k)?;

        let mut atten_score = q.matmul(&k.t()?)?; // (bs , n_head , seq_len , seq_len)

        if need_mask {
            atten_score = fillmask(mask, &atten_score, f32::NEG_INFINITY)?;
        }

        let atten_score = atten_score.broadcast_mul(&self.d_sqrt)?; // (bs , n_head , seq_len , seq_len)
        println!("atten_score {:?}", atten_score);
        let softmax = ops::softmax(&atten_score, D::Minus1)?; // (bs , n_head , seq_len , seq_len)
        println!("softmax {:?}", softmax);
        println!("v {:?}", v);
        let atten_wegiht = softmax.matmul(&v)?; // // (bs , n_head , seq_len , head_dim)
        println!("atten_wegiht {:?}", atten_wegiht);
        // 融合多头
        let atten_wegiht = atten_wegiht
            .transpose(1, 2)?
            .reshape((bs, seq_len, self.out_dim))?;

        self.out_proj.forward(&atten_wegiht)
    }
}

pub struct GroupAttention {
    w_q: Linear,
    w_k: Linear,
    w_v: Linear,

    out_proj: Linear,

    n_head: usize, // 表示多少个头

    n_kv_head: usize,  // 表示 kv head 有几个
    group_size: usize, // 表示 一个 q矩阵 共享几个 kv_head

    head_dim: usize, // 表示每个头的维度
    out_dim: usize,  // 表示输出的维度

    d_sqrt: Tensor,
}

impl GroupAttention {
    pub fn new(
        vb: VarBuilder,
        n_head: usize,
        in_dim: usize,
        out_dim: usize,
        device: &Device,
        n_kv_head: usize,
    ) -> Result<Self> {
        assert_eq!(out_dim % n_head, 0, "out_dim must be divisible by n_head");
        assert_eq!(
            n_head % n_kv_head,
            0,
            "n_head must be divisible by n_kv_head"
        );

        let head_dim = out_dim / n_head;
        let w_q = linear_no_bias(in_dim, out_dim, vb.pp("w_q"))?;
        let w_k = linear_no_bias(in_dim, head_dim * n_kv_head, vb.pp("w_k"))?;
        let w_v = linear_no_bias(in_dim, head_dim * n_kv_head, vb.pp("w_v"))?;

        let out_proj = linear(out_dim, out_dim, vb.pp("out_proj"))?;

        let group_size = n_head / n_kv_head;

        let d_sqrt = 1.0 / (head_dim as f32).sqrt();
        let d_sqrt = Tensor::new(d_sqrt, device)?;

        Ok(Self {
            w_q,
            w_k,
            w_v,
            out_proj,
            n_head,
            n_kv_head,
            group_size,
            head_dim,
            out_dim,
            d_sqrt,
        })
    }

    pub fn forward(&self, x: &Tensor, buffer: &mut SharedBuffer) -> Result<Tensor> {
        let (bs, seq_len, _) = x.dims3()?;
        let (mask, rope) = buffer.get(seq_len, self.head_dim, x.device())?;
        // 计算 q,k,v
        // (bs , nhead , seq_len , head_dim)
        let q = self
            .w_q
            .forward(&x)?
            .reshape((bs, seq_len, self.n_head, self.head_dim))?
            .transpose(1, 2)?;
        // (bs , n_kv_head , seq_len , head_dim)
        let k = self
            .w_k
            .forward(&x)?
            .reshape((bs, seq_len, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?;
        let v = self
            .w_v
            .forward(&x)?
            .reshape((bs, seq_len, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?;
        // 给 q,k 加 位置旋转编码
        let q = rope.forward(&q)?;
        let k = rope.forward(&k)?;
        println!("k: {:?}", k);
        // 共享 k,v
        let v = v.repeat((1, self.group_size, 1, 1))?; // 这里 repeat 之后 维度 才会和 q 一致
        let k = k.repeat((1, self.group_size, 1, 1))?; // (bs , n_head , seq_len , head_dim)
        println!("k: {:?}", k);
        // q * k^T
        let atten_score = q.matmul(&k.t()?)?; // (bs , n_head , seq_len , seq_len)
        // 加 mask
        let atten_score = fillmask(&mask, &atten_score, f32::NEG_INFINITY)?;
        // 除以 d_sqrt
        let atten_score = atten_score.broadcast_mul(&self.d_sqrt)?; //  (bs , n_head , seq_len , seq_len)
        println!("atten_score: {:?}", atten_score);
        // 归一化
        let softmax = ops::softmax(&atten_score, D::Minus1)?;
        // 加权
        let atten_wegiht = softmax.matmul(&v)?; // (bs , n_head , seq_len , head_dim)
        // 融合多头 . 把维度还原回去
        let atten_wegiht = atten_wegiht
            .transpose(1, 2)?
            .reshape((bs, seq_len, self.out_dim))?;

        self.out_proj.forward(&atten_wegiht)
    }
}

pub struct GroupAttentionWithCache {
    w_q: Linear,
    w_v: Linear,
    w_k: Linear,

    out_proj: Linear,

    n_head: usize,

    n_kv_head: usize,
    group_size: usize,

    head_dim: usize,
    in_dim: usize,
    out_dim: usize,

    d_sqrt: Tensor,

    cache_k: Option<Tensor>,
    cache_v: Option<Tensor>,

    max_content: usize,
}

impl GroupAttentionWithCache {
    pub fn new(
        vb: VarBuilder,
        in_dim: usize,
        n_head: usize,
        n_kv_head: usize,
        out_dim: usize,
        device: &Device,
        max_content: usize,
    ) -> Result<Self> {
        let head_dim = out_dim / n_head;

        let w_k = linear_no_bias(in_dim, head_dim * n_kv_head, vb.pp("w_k"))?;
        let w_v = linear_no_bias(in_dim, head_dim * n_kv_head, vb.pp("w_v"))?;
        let w_q = linear_no_bias(in_dim, out_dim, vb.pp("w_q"))?;

        let out_proj = linear_no_bias(out_dim, out_dim, vb.pp("out_proj"))?;

        let group_size = n_head / n_kv_head;

        let d_sqrt = 1.0 / (head_dim as f32).sqrt();
        let d_sqrt = Tensor::new(d_sqrt, device)?;

        Ok(Self {
            w_q,
            w_v,
            w_k,
            out_proj,
            n_head,
            n_kv_head,
            group_size,
            head_dim,
            in_dim,
            out_dim,
            d_sqrt,
            cache_k: None,
            cache_v: None,
            max_content,
        })
    }

    pub fn forward(
        &mut self,
        x: &Tensor,
        buf: &mut SharedBuffer,
        pos_idx: usize,
        need_cache: bool,
    ) -> Result<Tensor> {
        let (bs, seq_len, _) = x.dims3()?;

        // 计算 q ，k ,v
        let mut q = self
            .w_q
            .forward(x)?
            .reshape((bs, seq_len, self.n_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let mut k = self
            .w_k
            .forward(x)?
            .reshape((bs, seq_len, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let mut v = self
            .w_v
            .forward(x)?
            .reshape((bs, seq_len, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        // k , v 添加 rope
        let (mask, rope) = buf.get(self.max_content, self.head_dim, x.device())?;
        if need_cache {
            k = rope.apply(&k, pos_idx)?;
            q = rope.apply(&q, pos_idx)?;

            if self.cache_k.is_none() {
                self.cache_k = Some(k.clone());
                self.cache_v = Some(v.clone());
            } else {
                if let Some(_cache_k) = &self.cache_k {
                    k = Tensor::cat(&[_cache_k, &k], D::Minus2)?;
                    self.cache_k = Some(k.clone());
                }
                if let Some(_cache_v) = &self.cache_v {
                    v = Tensor::cat(&[_cache_v, &v], D::Minus2)?;
                    self.cache_v = Some(v.clone());
                }
            }
        } else {
            k = rope.forward(&k)?;
            q = rope.forward(&q)?;
        }
        println!("k : {:?}", k);
        println!("v : {:?}", v);

        // 由于 k , v 的 维度不一致，所以这里要 repeat 一下
        let k = k.repeat((1, self.group_size, 1, 1))?;
        let v = v.repeat((1, self.group_size, 1, 1))?;

        let mut score = q.matmul(&k.t()?)?;

        if seq_len != 1 {
            // 加掩码
            score = fillmask(&mask, &score, f32::NEG_INFINITY)?;
        }
        println!("mask score {:?}", score);
        // 除以 d_sqrt
        let atten_score = score.broadcast_mul(&self.d_sqrt)?;

        // softmax
        let atten_weight = ops::softmax(&atten_score, D::Minus1)?;
        println!("atten_weight {:?}", atten_weight);
        println!("v {:?}", v);

        //  加权
        let atten_weight = atten_weight.matmul(&v)?;

        // 融合权重
        let atten_wegiht = atten_weight
            .transpose(1, 2)?
            .reshape((bs, seq_len, self.out_dim))?;

        self.out_proj.forward(&atten_wegiht)
    }
}

#[cfg(test)]
mod test {

    use super::*;
    #[test]
    fn test_tensor() -> Result<()> {
        let device = Device::metal_if_available(0)?;

        let tensor = Tensor::from_vec(vec![1.0 as f32, 2.0, 3.0], (1, 3), &device)?;

        println!("{}", tensor);

        let broadcast = tensor.broadcast_as((1, 4, 3, 3))?;

        println!("{}", broadcast);

        Ok(())
    }
}

fn main() -> Result<()> {
    // let file_content = file::get_mnbvc_file("src/assets/mnbvc.jsonl");
    // println!("file_content: {}", file_content);
    // Ok(())

    let device = Device::metal_if_available(0)?;

    let tokenizer =
        Tokenizer::from_file("src/assets/tokenizer.json").map_err(|e| Error::msg(e.to_string()))?;

    let vocab_size = tokenizer.get_vocab_size(true);

    let txt = get_mnbvc_file("src/assets/0.json");

    let seq_len = 32;
    let stride = 32;
    let batch_size = 2;
    let token_dataset = TokenDataset::new(txt, &tokenizer, seq_len, stride, &device)?; // n * 32
    let mut data_loader = DataLoader::new(token_dataset, batch_size, true);
    data_loader.reset()?;

    let (x, y) = data_loader.next().unwrap()?; // x 维度 2*32
    println!("x {:?}", x);
    let embedding_dim = 64;

    let var_map = VarMap::new();
    let vb = VarBuilder::from_varmap(&var_map, candle_core::DType::F32, &device);

    let embedding = embedding(vocab_size, embedding_dim, vb.pp("embedding"))?;
    let encode = embedding.forward(&x)?; // 维度 2 * 32 * 256

    let pos_embedding = SinCosPosEmbedding::new(seq_len, embedding_dim, &device)?; // 32 * 256
    let encode: Tensor = encode.broadcast_add(&pos_embedding.pos_embedding)?; // 2 * 32 * 256
    println!("encode: {:?}", encode);

    // let attention_layer =
    //     DotProductAttention::new(vb.pp("attention"), embedding_dim, embedding_dim, &device)?;

    // // let attention = attention_layer.forward(&encode)?; // 2 * 32 * 256
    // let attention = attention_layer.forward_with_mash(&encode)?;
    // println!("attention: {:?}", attention);

    let mut buffer = SharedBuffer::new();

    let n_head = 4;
    let n_kv_head = 2;
    // let attention = MultiHeadAttention::new(
    //     vb.pp("attention"),
    //     n_head,
    //     embedding_dim,
    //     embedding_dim,
    //     &device,
    // )?;

    // // let encode = attention.forward(&encode, true)?;
    // let encode = attention.forward_with_buffer(&encode, true, &mut buffer)?;

    // let group_attention = GroupAttention::new(
    //     vb.pp("attention"),
    //     n_head,
    //     embedding_dim,
    //     embedding_dim,
    //     &device,
    //     n_kv_head,
    // )?;
    // let encode = group_attention.forward(&encode, &mut buffer)?;

    let mut group_attention_cache = GroupAttentionWithCache::new(
        vb.pp("attention"),
        embedding_dim,
        n_head,
        n_kv_head,
        embedding_dim,
        &device,
        seq_len,
    )?;

    let encode = group_attention_cache.forward(&encode, &mut buffer, 0, false)?;
    println!("encode forward : {:?}", encode);

    // 推理过程
    let train_token = tokenizer
        .encode("你好可爱呀", true)
        .map_err(|e| Error::Msg((format!("tokenizer encode {}", e))))?;
    let train_token_ids = train_token.get_ids();
    println!("train_token_ids {}", train_token_ids.len());
    let train_tensor = Tensor::new(train_token_ids, &device)?;
    let train_tensor = train_tensor.unsqueeze(0)?;

    let train_encode = embedding.forward(&train_tensor)?;
    println!("train_encode : {:?}", train_encode); // 1,3,64
    let encode = group_attention_cache.forward(&train_encode, &mut buffer, 0, true)?;
    println!("train encode {:?}", encode);

    let pos_idx = train_token_ids.len();
    let train_tensor = Tensor::new(3589 as u32, &device)?;
    let train_tensor = train_tensor.unsqueeze(0)?.unsqueeze(0)?;

    let train_encode = embedding.forward(&train_tensor)?;
    let encode = group_attention_cache.forward(&train_encode, &mut buffer, pos_idx, true)?;
    println!("train2 encode {:?}", encode);

    Ok(())
}

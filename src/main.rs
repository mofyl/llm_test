use core::f32;

use candle_core::{D, Device, Error, Result, Tensor};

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

pub struct rope {
    sin: Tensor,
    cos: Tensor,
}

impl rope {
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
        println!("x_dims {}", x);
        let mut new_dims = x_dims.to_vec();
        new_dims[x_dims.len() - 1] = x_dims[x_dims.len() - 1] / 2;

        new_dims.push(2);

        let x_reshape = x.reshape(new_dims)?; // [bs , seq_len , embedding_dim / 2 , 2]
        println!("x_reshape {}", x_reshape);
        let x1 = x_reshape.narrow(D::Minus1, 0, 1)?; // [bs , seq_len , embedding_dim / 2 , 1]
        let x2 = x_reshape.narrow(D::Minus1, 1, 1)?; // [bs , seq_len , embedding_dim / 2 , 1]
        println!("x1 {}", x1);
        println!("x2 {}", x2);

        let x2 = x2.affine(-1.0, 0.0)?;

        let rotate_stack_x = Tensor::stack(&[x2, x1], D::Minus1)?; // [bs , seq_len , embedding_dim / 2 , 1 , 2]
        println!("rotate_stack_x {}", rotate_stack_x);

        let x_faltten = rotate_stack_x.flatten(D::Minus(3), D::Minus1)?; // [bs , seq_len , embedding_dim ]
        println!("x_faltten {}", x_faltten);

        let x_sin = x_faltten.broadcast_mul(&self.sin)?;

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
        /*

                        这里不能直接 reshape 为 (bs , n_head , seq_len , head_dim)

                        bs = 2, seq_len = 4, n_head = 2, head_dim = 3
                        embedding_dim = n_head * head_dim = 6

                        比如原始数据为：(bs , seq_len ,embedding_dim )
                        [
                            [[0,1,2,3,4,5],    ← batch 0, position 0, 6维向量
                            [6,7,8,9,10,11],  ← batch 0, position 1
                            [12,13,14,15,16,17],
                            [18,19,20,21,22,23]],

                            [[24,25,26,27,28,29],  ← batch 1, position 0
                            [...],
                            ...]
                        ]
                        reshape 是内存顺序不变，强行切分：(bs , n_head , seq_len , head_dim)
                        [
                          [  // batch 0
                            [  // head 0
                              [0,1,2],      ← 这是 position 0 的前3个数
                              [3,4,5],      ← 这是 position 0 的后3个数  ❌ 错了！, 这里应该处理 6,7,8
                              [6,7,8],      ← 这是 position 1 的前3个数
                              [9,10,11],    ← 这是 position 1 的后3个数  ❌ 混乱了！
                            ],
                            [  // head 1
                              [12,13,14],   ← 实际是 position 2 的数据  ❌ 完全错位！
                              ...
                            ]
                          ]
                        ]

                        正确的顺序应该是：
                        第一步reshape (bs, seq_len, n_head, head_dim)
                        [
                  [  // batch 0
                    [  // seq 0
                      [0,1,2],      ← head 0 的数据
                      [3,4,5],      ← head 1 的数据
                    ],
                    [  // seq 1
                      [6,7,8],      ← head 0 的数据
                      [9,10,11],    ← head 1 的数据
                    ],
                    [  // seq 2
                      [12,13,14],   ← head 0
                      [15,16,17],   ← head 1
                    ],
                    [  // seq 3
                      [18,19,20],   ← head 0
                      [21,22,23],   ← head 1
                    ]
                  ],
                  ...
                ]
                第二步：transpose(1, 2) - 交换 seq_len 和 n_head 维度
        [
          [  // batch 0
            [  // head 0
              [0,1,2],      ← seq 0 的 head 0 数据  ✓
              [6,7,8],      ← seq 1 的 head 0 数据  ✓
              [12,13,14],   ← seq 2 的 head 0 数据  ✓
              [18,19,20],   ← seq 3 的 head 0 数据  ✓
            ],
            [  // head 1
              [3,4,5],      ← seq 0 的 head 1 数据  ✓
              [9,10,11],    ← seq 1 的 head 1 数据  ✓
              [15,16,17],   ← seq 2 的 head 1 数据  ✓
              [21,22,23],   ← seq 3 的 head 1 数据  ✓
            ]
          ],
          ... // 每个batch 都是一样的，两个head，每个head 中处理全部 seq 的数据
        ]


                        */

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
    let embedding_dim = 256;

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
    let n_head = 4;
    let attention = MultiHeadAttention::new(
        vb.pp("attention"),
        n_head,
        embedding_dim,
        embedding_dim,
        &device,
    )?;

    let encode = attention.forward(&encode, true)?;

    println!("encode forward : {:?}", encode);
    Ok(())
}

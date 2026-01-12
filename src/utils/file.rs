use serde::Deserialize;
use std::{
    fs::File,
    io::{BufRead, BufReader},
};

// 定义段落结构
#[derive(Debug, Deserialize)]
#[allow(unused)]
struct Paragraph {
    #[serde(rename = "行号")]
    line_number: i64,

    #[serde(rename = "是否重复")]
    is_duplicate: bool,

    #[serde(rename = "是否跨文件重复")]
    is_cross_file_duplicate: bool,

    #[serde(rename = "md5")]
    md5_hash: String,

    #[serde(rename = "内容")]
    content: String,
}

// 定义文件记录结构
#[derive(Debug, Deserialize)]
#[allow(unused)]
struct FileRecord {
    #[serde(rename = "文件名")]
    filename: String,

    #[serde(rename = "是否待查文件")]
    needs_check: bool,

    #[serde(rename = "是否重复文件")]
    is_duplicate_file: bool,

    #[serde(rename = "文件大小")]
    file_size: i64,

    #[serde(rename = "simhash")]
    simhash: u64,

    #[serde(rename = "最长段落长度")]
    max_paragraph_length: i64,

    #[serde(rename = "段落数")]
    paragraph_count: i64,

    #[serde(rename = "去重段落数")]
    deduplicated_paragraph_count: i64,

    #[serde(rename = "低质量段落数")]
    low_quality_paragraph_count: i64,

    #[serde(rename = "段落")]
    paragraphs: Vec<Paragraph>,
}

pub fn get_mnbvc_file(file_path: &str) -> String {
    let file = File::open(file_path).expect("file open err");

    let reader = BufReader::new(file);

    let mut all_line_str = String::new();

    let mut i = 0;

    for line in reader.lines() {
        i += 1;
        // 这里从中间拿数据
        if i < 100 {
            continue;
        }

        let line_str = line.expect("reader line err");

        let record: FileRecord = serde_json::from_str(&line_str).expect("json parse err");

        let mut line_content = String::new();
        for para in record.paragraphs.iter() {
            line_content += &para.content;
            line_content += "\n";
        }

        all_line_str += &line_content;
        all_line_str += "<|endoftext|>";
        if i > 10000 {
            break;
        }
    }
    println!("total line number: {}", i);
    all_line_str
}

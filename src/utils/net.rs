use candle_nn::VarMap;


pub fn print_var_map(var_map : &VarMap) {
    let var_map_data = var_map.data().lock().unwrap();
    let mut parm_count = 0;
    for (k ,v) in  var_map_data.iter() {
        println!("k: {}, v: {}", k, v);
        parm_count += v.elem_count()
        
    }
    println!("parm_count: {}", parm_count);
}

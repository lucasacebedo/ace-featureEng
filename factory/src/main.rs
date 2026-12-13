#![forbid(unsafe_code)]

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(message) = factory::dispatch(&args) {
        eprintln!("{message}");
        std::process::exit(1);
    }
}

use nexus::model::model;

fn main() {
    let m = model::load("../../nexus-3b-chat-q4_0.gguf").unwrap();
    for li in [2usize, 15, 31] {
        let l = &m.layers[li];
        for kind in ["gate", "up", "down"] {
            let ts: Vec<_> = (0..4)
                .map(|e| match kind {
                    "gate" => *m.tensor(l.expert_gate[e]),
                    "up" => *m.tensor(l.expert_up[e]),
                    _ => *m.tensor(l.expert_down[e]),
                })
                .collect();
            let n = 4096usize.min(ts[0].n_elements as usize / 2);
            let same = (1..4).all(|e| {
                let a = ts[0].data;
                let b = ts[e].data;
                unsafe { std::slice::from_raw_parts(a, n) == std::slice::from_raw_parts(b, n) }
            });
            println!(
                "layer={} {} elems={} first_{}_bytes_identical={}",
                li, kind, ts[0].n_elements, n, same
            );
        }
    }
}

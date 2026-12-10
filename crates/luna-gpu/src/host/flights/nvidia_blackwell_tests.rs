use super::is_nvidia_blackwell_description;

#[test]
fn is_nvidia_blackwell_description_distinguishes_blackwell_from_ada_and_ampere() {
    for blackwell in [
        "NVIDIA GeForce RTX 5060 Laptop GPU",
        "NVIDIA GeForce RTX 5070 Ti",
        "NVIDIA GeForce RTX 5080",
        "NVIDIA GeForce RTX 5090",
        "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
    ] {
        assert!(is_nvidia_blackwell_description(blackwell), "{blackwell}");
    }
    for other in [
        "NVIDIA GeForce RTX 4070 Ti SUPER",
        "NVIDIA GeForce RTX 4060 Ti",
        "NVIDIA GeForce RTX 3070 Ti",
        "Quadro RTX 5000",
        "NVIDIA RTX 5000 Ada Generation",
    ] {
        assert!(!is_nvidia_blackwell_description(other), "{other}");
    }
}

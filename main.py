"""
Deep Mixture of Experts (Deep MoE) for Construction Safety Informatics
Unified CLI Execution & Benchmark Suite.
"""
import os
import sys
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(HERE, 'src')
sys.path.insert(0, SRC_DIR)

def main():
    parser = argparse.ArgumentParser(
        description="Deep MoE for Construction Safety - Execution & Benchmark Suite"
    )
    parser.add_argument(
        '--mode',
        type=str,
        default='moe_v2',
        choices=['moe_v1', 'moe_v2', 'sota_minilm', 'leakage_audit', 'sensitivity', 'test_all'],
        help="Pipeline to run: 'moe_v1', 'moe_v2', 'sota_minilm', 'leakage_audit', 'sensitivity', 'test_all'"
    )
    args = parser.parse_args()

    print("=" * 80)
    print(f"Executing Deep MoE Framework | Mode: {args.mode.upper()}")
    print("=" * 80)

    if args.mode == 'moe_v1':
        import DeepMoE_OSHA_Safety
    elif args.mode == 'moe_v2':
        import deepmoe_v2
    elif args.mode == 'sota_minilm':
        import run_all_minilm_sota
    elif args.mode == 'leakage_audit':
        import test_adversarial_leakage
        test_adversarial_leakage.main()
    elif args.mode == 'sensitivity':
        import rerun_clean_sensitivity
    elif args.mode == 'test_all':
        print("[1/3] Running Zero-Leakage Adversarial Audit...")
        import test_adversarial_leakage
        test_adversarial_leakage.main()
        print("\n[2/3] Running Deep MoE Master Suite...")
        import DeepMoE_OSHA_Safety
        print("\n[3/3] Running Deep MoE v2 Model...")
        import deepmoe_v2

if __name__ == '__main__':
    main()

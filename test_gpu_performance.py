#!/usr/bin/env python3
"""
Test GPU/Metal acceleration performance
"""

import time
from agent.agent import Agent

def test_performance():
    """Test inference speed with GPU enabled"""
    
    print("="*60)
    print("GPU/Metal Performance Test")
    print("="*60)
    
    # Initialize agent (will use GPU if available)
    print("\n1. Initializing agent...")
    start_init = time.time()
    agent = Agent("models/llama-3-8b-instruct.gguf")
    init_time = time.time() - start_init
    print(f"   Initialization time: {init_time:.2f}s")
    
    # Test 1: Simple generation
    print("\n2. Test: Simple generation")
    start = time.time()
    response = agent.simple_generate("What is AI?")
    elapsed = time.time() - start
    print(f"   Time: {elapsed:.2f}s")
    print(f"   Response length: {len(response)} chars")
    print(f"   Tokens/sec: ~{len(response.split()) / elapsed:.1f}")
    
    # Test 2: Decision making (should be fast)
    print("\n3. Test: Decision making")
    start = time.time()
    decision = agent.decide(
        "Can you summarize this article?",
        choices=["answer_question", "summarize_text", "translate"]
    )
    elapsed = time.time() - start
    print(f"   Time: {elapsed:.2f}s")
    print(f"   Decision: {decision}")
    
    # Test 3: Multiple quick decisions
    print("\n4. Test: 5 quick decisions")
    start = time.time()
    for i in range(5):
        decision = agent.decide(
            f"Request {i+1}: Help me with task {i+1}",
            choices=["analyze", "research", "summarize", "answer"]
        )
    total_time = time.time() - start
    avg_time = total_time / 5
    print(f"   Total time: {total_time:.2f}s")
    print(f"   Average per decision: {avg_time:.2f}s")
    print(f"   Decisions/sec: {5/total_time:.2f}")
    
    print("\n" + "="*60)
    print("Performance Test Complete")
    print("="*60)
    print(f"\nSummary:")
    print(f"  Model load time: {init_time:.2f}s")
    print(f"  First generation: {elapsed:.2f}s")
    print(f"  Average decision time: {avg_time:.2f}s")
    
    # Expected improvements with GPU:
    print(f"\nExpected with GPU/Metal:")
    print(f"  - 2-5x faster inference")
    print(f"  - Lower CPU usage")
    print(f"  - Better for batch processing")

if __name__ == "__main__":
    try:
        test_performance()
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print("\nMake sure you have:")
        print("1. Downloaded a GGUF model")
        print("2. Placed it in the models/ directory")
        print("3. Updated the model path")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


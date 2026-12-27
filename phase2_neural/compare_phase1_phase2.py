# fill NEURAL_ACC with the number mlp_real_data.py printed
PHASE1_BASELINE = 0.690
PHASE1_LOGREG = 0.973
PHASE1_RF = 0.984
NEURAL_ACC = None  # <-- replace with your real result

print("Phase 1 vs phase 2, on the same real test set:")
print(f"  Majority-class baseline : {PHASE1_BASELINE:.3f}")
print(f"  Logistic regression     : {PHASE1_LOGREG:.3f}")
print(f"  Random forest           : {PHASE1_RF:.3f}")
print(f"  Neural network (MLP)    : {NEURAL_ACC}")

if NEURAL_ACC is not None:
    if NEURAL_ACC > max(PHASE1_LOGREG, PHASE1_RF):
        print("\nVerdict: the neural net beat your best phase-1 model.")
    else:
        print("\nVerdict: the neural net did NOT beat phase 1's best classical model.")
        print("This is a real, expected result at this data size (548 docs) —")
        print("not a bug. Deep learning needs more data to show its advantage.")
"""Run every Part A experiment (about 2 minutes).  Outputs go to results/."""

import exp1_shortest_paths
import exp2_admission
import exp3_assignment
import exp4_pipeline_timing

if __name__ == "__main__":
    print("== A1 shortest paths ==")
    exp1_shortest_paths.part1()
    exp1_shortest_paths.part2()
    print("== A2 admission ==")
    exp2_admission.part1()
    exp2_admission.part2()
    exp2_admission.part3()
    print("== A3 assignment ==")
    exp3_assignment.main()
    print("== A4 Part A timing ==")
    exp4_pipeline_timing.main()

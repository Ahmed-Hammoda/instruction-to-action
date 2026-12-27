# References

Sources of the workplaces, models and data in the simulation of version 3.

- [Where these arms are really used](#where-these-arms-are-really-used)
- [Sizes](#sizes)
- [Models and pictures that we use](#models-and-pictures-that-we-use)
- [What we made ourselves](#what-we-made-ourselves)

## Where these arms are really used

The ten kinds of workplace in `ita_sim/places.py` follow real uses of the six arms or of close relatives.
Each place is our own drawing of such a workplace, not a copy of one real site.

Most of these pages are published by the makers of the robots. Their numbers are their own claims, so we do not repeat them here.
The last column says how well the source fits. Links checked on 27 December 2026.

| Workplace | Rooms | What the source describes | How well it fits |
|---|---|---|---|
| Machine tending | 501-530 | A UR5e loads parts into a CNC machine at Toolcraft [1, 2]. FANUC names this use for the CRX-5iA [3], and a ready cell with a CRX arm is on sale [4] | Good: same arm, real customer |
| Production line | 601-630 | KUKA LBR iiwa in series production at BMW Dingolfing [5, 6]; UR robots for pick and place, screws, assembly and packing at JUNG [7]; a UR10 at PSA Sochaux [8] | Good: real factories, partly with other sizes of the arm |
| Assembly bench | 701-730 | LBR iiwa screws a coupling onto a crankshaft, Fraunhofer IPA [9]; assembly with FANUC CRX arms [10] | Good for the task; sample projects |
| Packing station | 801-830 | UR5 and UR3 at Darex, for assembly, box folding and packing [11]; order packing [12, 13] | Good: real customers |
| Test bench | 901-930 | A Franka arm in the function test of electronics at Frank Elektronik, with a double gripper [15]; Franka arms offered for electronics production [14] | Good: real customer, told by the seller |
| Chemistry laboratory | 1001-1030 | The mobile robotic chemist, a KUKA iiwa on a mobile base [16]; self-driving laboratories with a UR5e on a mobile base and with small arms at a hotplate, shaker and vial racks [17, 18, 19] | Very good: scientific papers |
| Blood laboratory | 1101-1130 | Two UR5 sort blood samples at Gentofte Hospital, next to a conveyor and without a fence [20, 21] | Good: real hospital |
| Hospital room | 1201-1230 | KUKA LBR Med for ultrasound, needle guidance and rehabilitation [22, 23, 24, 25] | Partly: mostly demonstrations and products of partners |
| Coffee kiosk | 1301-1330 | A robot coffee shop with a UFACTORY arm [26] | Partly: the page does not name the arm |
| Classroom | 1401-1430 | SO-101 documentation [27], and a course with a small light box on a table [28]; Franka arms for research and teaching [29] | Good for the arm; the classroom is our own idea |

1. Universal Robots, Toolcraft: https://universal-robots.com/case-stories/toolcraft-inc
2. The Robot Report, Toolcraft: https://www.therobotreport.com/toolcraft-ur-e-series-cobot-increase-throughput/
3. FANUC America, CRX-5iA: https://www.fanucamerica.com/products/robot/crx-5ia
4. FANUC America, Collaborative JobShop Cell: https://crx.fanucamerica.com/cobot-and-go/collaborative-jobshop-cell
5. KUKA, robot assembly at BMW Dingolfing: https://kuka.com/en-de/industries/solutions-database/2016/09/solution-systems-hrc-robot-assembly
6. International Federation of Robotics, on the same station: https://ifr.org/ifr-press-releases/news/now-the-robot-gets-a-grip-on-things
7. Universal Robots, Albrecht JUNG: https://www.universal-robots.com/case-stories/albrecht-jung-gmbh
8. Universal Robots, automotive e-book (2020): https://universal-robots.com/media/1815524/universal-robots-automotive-ebook-202007.pdf
9. Nanowerk, on the assembly project of Fraunhofer IPA (2014): https://www.nanowerk.com/news2/robotics/newsid=34814.php
10. FANUC America, assembly with CRX: https://crx.fanucamerica.com/applications/assembly
11. Universal Robots, Darex: https://www.universal-robots.com/case-stories/darex
12. Universal Robots, order packing: https://www.universal-robots.com/industries/logistics/robotic-order-packing
13. Universal Robots, bin picking and packing for online shops: https://www.universal-robots.com/blog/e-commerce-growth-drives-collaborative-innovation-in-automated-bin-picking-and-packaging
14. TQ, Franka Production 3 brochure (2022): https://www.tq-group.com/filedownloads/files/products/robotics/Franka_Production_3_Brochure_May2022.pdf
15. Computer & Automation, cobots automate electronics function tests: https://www.computer-automation.de/robotics-en/cobots-automate-electronics-function-tests.htm
16. B. Burger et al., "A mobile robotic chemist", Nature 583, 237-241 (2020): https://doi.org/10.1038/s41586-020-2442-2
17. Mobile manipulation in a self-driving laboratory: https://arxiv.org/pdf/2510.19081
18. Self-driving laboratories: https://pmc.ncbi.nlm.nih.gov/articles/PMC11752899
19. University of British Columbia, laboratory testbed: https://systopia.cs.ubc.ca/testbed
20. Universal Robots, Gentofte Hospital: https://www.universal-robots.com/de/fallbeispiele/gentofte-hospital/
21. Universal Robots, "Time is the best medicine": https://www.universal-robots.com/blog/time-is-the-best-medicine
22. KUKA, robots in medicine: https://www.kuka.com/healthcare
23. KUKA, the rehabilitation robot ROBERT with an LBR Med: https://www.kuka.com/en-de/industries/solutions-database/2019/08/robert-from-life-science-robotics
24. KUKA, human-robot collaboration in medicine (2016): https://kuka.com/en-de/company/press/news/2016/06/mrk-in-der-medizintechnik
25. Nature, sponsored article on the LBR Med: https://www.nature.com/articles/d42473-018-00004-4
26. UFACTORY, case studies: https://www.ufactory.cc/?p=1501
27. LeRobot, SO-101: https://huggingface.co/docs/lerobot/so101
28. NVIDIA, building the workspace for the SO-101: https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/05-building-workspace.html
29. Franka Robotics, Franka Research 3: https://franka.de/research

## Sizes

- Working height at a conveyor and reach over it: Canadian Centre for Occupational Health and Safety, https://www.ccohs.ca/oshanswers/ergonomics/conveyor_ergonomics.html
- Working height at a workstation: Bosch Rexroth, https://www.boschrexroth.com/en/us/blog/at/eight-principles-for-ergonomic-workstation-design-us/
- Place of the arm in front of a machine: Haas, layout drawing of a robot cell, https://www.haascnc.com/content/dam/haascnc/ecommerce-assets/linedrawings/robotic-automation/cobot/linedrawings/08-1949%20LAYOUT%20DRAWING.pdf
- Layout of a robot cell: Robotiq, https://blog.robotiq.com/the-right-way-to-design-a-cobot-cell-layout

The sizes change from version to version of a place, so the policy does not learn one fixed layout.

## Models and pictures that we use

None of these files are in this repository. Everybody downloads them from their makers.

| What | From | Licence |
|---|---|---|
| House rooms, household objects, Franka FR3 with hand | [MolmoSpaces](https://github.com/allenai/molmospaces), Allen Institute for AI, based on [AI2-THOR](https://ai2thor.allenai.org/) | Code Apache 2.0, rooms and objects CC BY 4.0 |
| Universal Robots UR5e | [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), Google DeepMind, from [ROS-Industrial](https://github.com/ros-industrial/universal_robot) | BSD 3-Clause |
| FANUC CRX-5iA | MuJoCo Menagerie, from [fanuc_description](https://github.com/FANUC-CORPORATION/fanuc_description) | Apache 2.0 |
| KUKA LBR iiwa 14 | MuJoCo Menagerie, from [Drake](https://github.com/RobotLocomotion/drake) | BSD 3-Clause |
| UFACTORY xArm7 | MuJoCo Menagerie, from [xarm_ros](https://github.com/xArm-Developer/xarm_ros) | BSD 3-Clause |
| SO-101 | MuJoCo Menagerie, from [SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100), The Robot Studio | Apache 2.0 |
| 77 models (barrels, crates, shelves, tools, chairs, plants) and 50 surface pictures | [Poly Haven](https://polyhaven.com), full list in `ita_sim/places_files.json`; the page of each one is `https://polyhaven.com/a/<name>` | [CC0](https://polyhaven.com/license) |
| 547 models of 87 kinds of objects (tools, toys, food, electronics) | [Objaverse](https://objaverse.allenai.org/), in the MuJoCo version of MolmoSpaces. The author and licence of every model are in `ita_sim/library.json`; its page is `https://sketchfab.com/3d-models/<id>` | CC BY 4.0 (536), CC BY-SA 4.0 (10), CC0 (1) |

## What we made ourselves

These are written as code in `ita_sim/shapes.py`, `ita_sim/bases.py`, `ita_sim/places.py` and `ita_sim/parts.py`, because we found no free model that fits:

- the four bases of the arms: steel stand, cabinet, aluminium frame, mobile base
- CNC machines, conveyors, fences, pallet racks, cartons, tunnels, workbenches with tool walls, measuring instruments
- laboratory benches, fume hoods, hotplates, balances, centrifuges, vial and blood tube racks, analysers
- the 15 objects that the arms move there (gear, shaft, hex nut, bolt, bearing, metal block, valve, battery, screwdriver, tape roll, cardboard box, sample tube, beaker, pill bottle, medicine box) and the tray; for these we did not look for free models, our own can change size and colour
- the hospital bed with its wall panel, the coffee counter with its machine, the classroom tables and the light box

They follow the general look of such machines. They are not models of a product, and they carry no brand names.

# Anatomix + MIND-SSC

This is the 28-channel descriptor that the Anatomix paper uses for registration (Section 3.2). It stacks 12 MIND-SSC channels and the 16 Anatomix channels. MIND-SSC runs with radius 1 and dilation 2, the settings of ConvexAdam, on the normalized Anatomix input. It needs the Anatomix clone and checkpoints described in `../anatomix/README.md`.

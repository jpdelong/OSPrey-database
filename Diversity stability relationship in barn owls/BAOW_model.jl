function BAOW_model(du, u, p, t)

    # parameters
    owl_mass = p.owl_mass
    d_owl = p.d_owl
    GGE = p.GGE
    a_owl = p.a_owl
    h_owl = p.h_owl
    r_max = p.r_max
    K = p.K
    G = p.G

    # current states
    R1, R2, R3, R4, R5, R6, R7, R8, R9, R10, R11, R12, R13, R14, 
        R15, R16, R17, R18, R19, R20, R21, R22, R23, R24, R25, R26, R27, R28, O = u

    # sum up all the prey
    R_all = R1 + R2 + R3 + R4 + R5 + R6 + R7 + R8 + R9 + R10 + R11 + R12 + R13 + R14 + 
        R15 + R16 + R17 + R18 + R19 + R20 + R21 + R22 + R23 + R24 + R25 + R26 + R27 + R28

    # universal functional response denominator
    O_denominator = 1 + h_owl .* sum(a_owl .* max.(u[1:28].-G,0)) + 0.01 * O

    # Evaluate differential equations

    # prey equations
    du[1] =  r_max[1] * R1   * (1 - (R1 + 0.25  * (R_all - R1))  / K[1])  - a_owl[1] * (R1-G) * O / O_denominator
    du[2] =  r_max[2] * R2   * (1 - (R2 + 0.25  * (R_all - R2))  / K[2])  - a_owl[2] * (R2-G) * O / O_denominator
    du[3] =  r_max[3] * R3   * (1 - (R3 + 0.25  * (R_all - R3))  / K[3])  - a_owl[3] * (R3-G) * O / O_denominator
    du[4] =  r_max[4] * R4   * (1 - (R4 + 0.25  * (R_all - R4))  / K[4])  - a_owl[4] * (R4-G) * O / O_denominator
    du[5] =  r_max[5] * R5   * (1 - (R5 + 0.25  * (R_all - R5))  / K[5])  - a_owl[5] * (R5-G) * O / O_denominator
    du[6] =  r_max[6] * R6   * (1 - (R6 + 0.25  * (R_all - R6))  / K[6])  - a_owl[6] * (R6-G) * O / O_denominator
    du[7] =  r_max[7] * R7   * (1 - (R7 + 0.25  * (R_all - R7))  / K[7])  - a_owl[7] * (R7-G) * O / O_denominator
    du[8] =  r_max[8] * R8   * (1 - (R8 + 0.25  * (R_all - R8))  / K[8])  - a_owl[8] * (R8-G) * O / O_denominator
    du[9] =  r_max[9] * R9   * (1 - (R9 + 0.25  * (R_all - R9))  / K[9])  - a_owl[9] * (R9-G) * O / O_denominator
    du[10] = r_max[10] * R10 * (1 - (R10 + 0.25 * (R_all - R10)) / K[10]) - a_owl[10] * (R10-G) * O / O_denominator
    du[11] = r_max[11] * R11 * (1 - (R11 + 0.25 * (R_all - R11)) / K[11]) - a_owl[11] * (R11-G) * O / O_denominator
    du[12] = r_max[12] * R12 * (1 - (R12 + 0.25 * (R_all - R12)) / K[12]) - a_owl[12] * (R12-G) * O / O_denominator
    du[13] = r_max[13] * R13 * (1 - (R13 + 0.25 * (R_all - R13)) / K[13]) - a_owl[13] * (R13-G) * O / O_denominator
    du[14] = r_max[14] * R14 * (1 - (R14 + 0.25 * (R_all - R14)) / K[14]) - a_owl[14] * (R14-G) * O / O_denominator
    du[15] = r_max[15] * R15 * (1 - (R15 + 0.25 * (R_all - R15)) / K[15]) - a_owl[15] * (R15-G) * O / O_denominator
    du[16] = r_max[16] * R16 * (1 - (R16 + 0.25 * (R_all - R16)) / K[16]) - a_owl[16] * (R16-G) * O / O_denominator
    du[17] = r_max[17] * R17 * (1 - (R17 + 0.25 * (R_all - R17)) / K[17]) - a_owl[17] * (R17-G) * O / O_denominator
    du[18] = r_max[18] * R18 * (1 - (R18 + 0.25 * (R_all - R18)) / K[18]) - a_owl[18] * (R18-G) * O / O_denominator
    du[19] = r_max[19] * R19 * (1 - (R19 + 0.25 * (R_all - R19)) / K[19]) - a_owl[19] * (R19-G) * O / O_denominator
    du[20] = r_max[20] * R20 * (1 - (R20 + 0.25 * (R_all - R20)) / K[20]) - a_owl[20] * (R20-G) * O / O_denominator
    du[21] = r_max[21] * R21 * (1 - (R21 + 0.25 * (R_all - R21)) / K[21]) - a_owl[21] * (R21-G) * O / O_denominator
    du[22] = r_max[22] * R22 * (1 - (R22 + 0.25 * (R_all - R22)) / K[22]) - a_owl[22] * (R22-G) * O / O_denominator
    du[23] = r_max[23] * R23 * (1 - (R23 + 0.25 * (R_all - R23)) / K[23]) - a_owl[23] * (R23-G) * O / O_denominator
    du[24] = r_max[24] * R24 * (1 - (R24 + 0.25 * (R_all - R24)) / K[24]) - a_owl[24] * (R24-G) * O / O_denominator
    du[25] = r_max[25] * R25 * (1 - (R25 + 0.25 * (R_all - R25)) / K[25]) - a_owl[25] * (R25-G) * O / O_denominator
    du[26] = r_max[26] * R26 * (1 - (R26 + 0.25 * (R_all - R26)) / K[26]) - a_owl[26] * (R26-G) * O / O_denominator
    du[27] = r_max[27] * R27 * (1 - (R27 + 0.25 * (R_all - R27)) / K[27]) - a_owl[27] * (R27-G) * O / O_denominator
    du[28] = r_max[28] * R28 * (1 - (R28 + 0.25 * (R_all - R28)) / K[28]) - a_owl[28] * (R28-G) * O / O_denominator

    # owl equation
    owl_births = (GGE/owl_mass) .* sum(a_owl .* p.masses .* max.(u[1:28].-G,0)) * O / O_denominator
    owl_deaths = d_owl * O
    du[29] = owl_births - owl_deaths

    return nothing
end


function BAOW_model3(du, u, p, t)

    # parameters
    owl_mass = p.owl_mass
    d_owl = p.d_owl
    GGE = p.GGE
    a_owl = p.a_owl
    h_owl = p.h_owl
    r_max = p.r_max
    K = p.K
    G = 10

    # current states
    R1, R2, R3, O = u

    # sum up all the prey
    R_all = R1 + R2 + R3

    # universal functional response denominator
    O_denominator = 1 + h_owl .* sum(a_owl .* max.(u[1:3].-G,0)) + 0.0 * O

    # Evaluate differential equations

    # prey equations
    du[1] =  r_max[1] * R1   * (1 - (R1 + 0.5  * (R_all - R1))  / K[1])  - a_owl[1] * (R1-G) * O / O_denominator
    du[2] =  r_max[2] * R2   * (1 - (R2 + 0.5  * (R_all - R2))  / K[2])  - a_owl[2] * (R2-G) * O / O_denominator
    du[3] =  r_max[3] * R3   * (1 - (R3 + 0.5  * (R_all - R3))  / K[3])  - a_owl[3] * (R3-G) * O / O_denominator

    # owl equation
    owl_births = (GGE/owl_mass) .* sum(a_owl .* p.masses .* max.(u[1:3].-G,0)) * O / O_denominator
    owl_deaths = d_owl * O
    du[4] = owl_births - owl_deaths

    return nothing
end


# BARN OWL DIVERSITY STABILITY ANALSYIS 
# this script processes barn owl diets for the space clearance rates
# runs food web models using this parameterization
# tests for a relationship between diversity and stability
# looks at the specific distributions of the space clearance rates

# the code is for the manuscript "" by 

# first block sets up the path and loads packages
begin 
    using CSV
    using DataFrames
    using GLMakie
    using Statistics
    using GLM
    using MixedModels
    using StatsBase
    using FreqTables
    using ColorSchemes
    using CategoricalArrays
    using DifferentialEquations
    using OrdinaryDiffEqFIRK
    using ForwardDiff
    using NLsolve
    using LinearAlgebra
    using Distributions
    using Random
    using LsqFit

    pwd() # check and confirm you are in the directory
    dir = "C:/Users/93652672/OneDrive - University of Nebraska/Documents/GitHub/OSPrey-database/Diversity stability relationship in barn owls/"

    cd(dir)

    plots_dir = "C:/Users/93652672/OneDrive - University of Nebraska/Documents/GitHub/OSPrey-database/Diversity stability relationship in barn owls/plots/"
    isdir(plots_dir) || mkpath(plots_dir)  

    include("BAOW_model.jl")
    include("cf_plot_regression.jl") # convenience function for plotting regressions with confidence bounds
    include("cf_plot_regression2.jl") # convenience function for plotting regressions with confidence bounds, handles weighted regressions too

end
# to create the environment, in the pkg repl (]), type generate BarnOwlGlobalDiet
# to activate the environment, in the pkg repl (]), type activate BarnOwlGlobalDiet

# pick a color gradient to use
# some cool ones are here, you choose
colorgrad = cgrad(:roma, 10, categorical = true, scale = :exp)
colorgrad = cgrad(:bukavu, 10, categorical = true, scale = :exp)
colorgrad = cgrad(:glasgow, 10, categorical = true, scale = :exp)
colorgrad = cgrad(:managua, 10, categorical = true, scale = :exp)

# =============================================================================
############# step 1, determine the body mass - density scaling relationship
# =============================================================================

begin

    df_density = CSV.read("Dataset_density2.csv",DataFrame) # read in density data
    df_density = df_density[findall(df_density.Order .!= "NA"),:] # drop everything that is rows with just NA

    # open up a vector to hold the body masses
    number_rows = size(df_density,1)
    masses = zeros(Float64,number_rows)

    # read in the body masses to pair with the densities
    df_bodymass = CSV.read("Dataset_predictions.csv",DataFrame) # read in density data

    # cycle through the density dataset and pass in the mammal body mass
    for i = 1:number_rows
        row_species = df_density.AcceptedName_COL[i]
        mass_to_fill = df_bodymass.BM[findall(df_bodymass.Species .== row_species)]
        if length(mass_to_fill) > 1
            mass_to_fill = mean(mass_to_fill)
        end
        if !isempty(mass_to_fill)
            masses[i] = mass_to_fill[]
        end
    end

    df_density[!, :BodyMass] .= masses
    df_density = df_density[findall(df_density.BodyMass .!= 0),:] # drop rows with 0 body mass
    df_density[!, :LogDensity] = log10.(df_density.Density_km) # log10 tranform the density
    df_density[!, :LogMass] = log10.(df_density.BodyMass) # log10 transform the body mass

    # model 1 - allometry with orders
    density_model_2 = lm(@formula(LogDensity ~ LogMass * Order), df_density)
    #lm_2 = lm(@formula(LogDensity ~ LogMass + Order), df_density)
    mainr2 = r2(density_model_2)

end
# =============================================================================
###### step 2, read in the barn owl diets
# =============================================================================
begin

    df_baow = CSV.read("BarnOwlDiets_20.csv",DataFrame) # read in diet data
        deleteat!(df_baow, df_baow.DataSet .== 2255) # there's one dataset (#2255) that was done without individuals

        unique(df_baow.DataSet)

        # reduce to only rows with prey identified to species or genus
            df_baow = filter(row -> row.IDLevel == "Species" || row.IDLevel == "Genus", df_baow)

        # drop everything but mammals
            df_baow = df_baow[occursin.("Mammalia", df_baow.PreyClass), :] # reduce the data set to only mammal prey

        # drop rows with 0 as the rarefied frequency
            df_baow = df_baow[findall(df_baow.Freqs_rare .!= 0),:] # drop rows with 0 body mass

        # drop rows with 0 body mass ======= NEED TO COME BACK AND FIND THESE MASSES
            df_baow = df_baow[findall(df_baow.PreyMass .!= 0),:] # drop rows with 0 body mass

        # drop rows with Afrosoricida - no density estimates for this order
            df_baow = df_baow[findall(df_baow.PreyOrder .!= "Afrosoricida"),:] # drop rows with 0 body mass

    df_meta = CSV.read("BarnOwlMeta_20.csv",DataFrame) # read in diet data
        deleteat!(df_meta, df_meta.DataSet .== 2255) # there's one dataset (#2255) that was done without individuals
        unique(df_meta.DataSet)

end
# =============================================================================
###### step 3, reduce to data sets that have prey per pellet data 
# =============================================================================

begin

    # we can directly eliminate rows withoout ppp in df_meta    
    df_meta_ppp = dropmissing(df_meta,:PreyPerPellet)

    unique(df_meta_ppp.RaptorScientificName)

    howmanystudies = length(unique(df_meta_ppp.DataSet))

    # in df_baow, we have to identify the datasets by id to drop them
    idx_to_drop = ismissing.(df_meta.PreyPerPellet) # which dataset ids have no ppp
    datasets_to_keep = df_meta.DataSet[findall(idx_to_drop .== 0)]

    # set up a loop to split and push datasets out to a dataset of datasets
    df_baow_ppp = DataFrame[]
    for i = 1:length(datasets_to_keep)
        push!(df_baow_ppp,df_baow[df_baow.DataSet .== datasets_to_keep[i],:]) # keep the ones that aren't missing
    end

    # add the log10 of prey mass
        df_baow[!, :LogMass] = log10.(df_baow.PreyMass) 

    # Need to convert the "orders" column to categorical type
        df_baow.group = categorical(df_baow.PreyOrder)
        # Then create a new column of the underlying integer codes
        df_baow.group_idx = levelcode.(df_baow.group)

    # open an empty vector to hold non-rarefied prey richness
    numb_prey_spp = zeros(Float64, howmanystudies)

    # open an empty vector to hold some other information
    baow_a_store = zeros(Float64, howmanystudies)
    sum_R = zeros(Float64, howmanystudies)

end
# ==========================================================================================
###### step 4, # cycle through the datasets to generate 
# ==========================================================================================

baow_h = 0.02 # handling time as previously identified in prior paper (DeLong et al 2027 ECOLOGY)

diet_datasets = DataFrame[]
baow_a_all = []

for i = 1:howmanystudies # in this loop, run through all the different diets
    println(i)
    j = df_meta_ppp.DataSet[i]
    #rare_richness = df_meta_ppp.DietRichness_rare[i]
    df_diet = df_baow[findall(df_baow.DataSet .== [j]),:]

    ################## check for the presence of prey identified only to genus
    # run through to find out if these should be allocated to prey identified to species
    # first check what rows have prey identified to genus
    test_genus = df_diet[findall(df_diet.IDLevel .== "Genus"),:] # drop rows with 0 body mass
    if size(test_genus,1) > 0 # only do this if there are prey id'd to genus
        genus_to_check = test_genus.PreyScientificName # pull out the genus sp names
        genus_split = split.(genus_to_check, " ") # split out the genus name from sp
        for zzz = 1:size(genus_split,1) # run a loop to check each genus
            temp_diet = test_genus # re-assign
            number_to_distribute = temp_diet.CountInt[zzz,:][] # how many prey to re-distribute
            subset_to_genus = df_diet[occursin.(genus_split[zzz][1], df_diet.PreyScientificName),:] # pull prey rows for that genus
            subset_to_genus = subset_to_genus[findall(subset_to_genus.PreyScientificName .!= genus_to_check[zzz]),:] # drop the genus id'd row
            to_add = round.(Int64, number_to_distribute .* subset_to_genus.CountInt ./ sum(subset_to_genus.CountInt)) # create vector to distribute
            if ~isempty(to_add)
                subset_to_genus.CountInt = subset_to_genus.CountInt .+ to_add # add the 
                to_drop = findall(occursin.(genus_split[zzz][1], df_diet.PreyScientificName)) # find original rows for genus
                deleteat!(df_diet, to_drop) # pull those original rows
                df_diet = vcat(subset_to_genus,df_diet) # re-assemble df_diet
            end
        end
    end
    ################## end of re-distribution block

    if sum(df_diet.CountInt) > 0
        #numb_diet = df_diet.CountInt
        #mass_diet = df_diet.LogMass
        order_diet = df_diet.PreyOrder
        new_x = DataFrame()
        new_x[!, :LogMass] = df_diet.LogMass
        new_x[!, :Order] = order_diet

        # here we need to predict the density from the mass and the order
        df_predict_y = predict(density_model_2,new_x)

        # add the mean predicted density to the data frame
        df_diet[!, :LogDensity] = df_predict_y
        df_diet[!, :Density] = 10 .^ (df_diet.LogDensity) # convert to non-log

        # calculate frequencies of diet items
        df_diet[!, :Frequencies] = df_diet.CountInt./ sum(df_diet.CountInt)

        # tally number of prey species
        numb_prey_spp[i] = size(df_diet,1)

        # calculate the a for the overall diet
        sum_R[i] = sum(df_diet.Density)
        p3 = df_meta_ppp.PreyPerPellet[i]
        baow_a_store[i] = -p3 / (p3 * sum_R[i] * (baow_h - 1))

        # get the a for each prey type in the database
        baow_a_by_prey = -(p3 .* df_diet.Frequencies) ./ ((p3 .* df_diet.Frequencies) .* df_diet.Density .* (baow_h - 1))
        #push!(baow_a_all,baow_a_by_prey) # push it to the array
        df_diet[!, :prey_a] = baow_a_by_prey

        # add the current indexed diet to the vector of diets
        push!(diet_datasets, df_diet)
    end
end

# ===================================================
# put all the processed data into the meta DataFrame
# ===================================================
df_meta_ppp[!, :numb_prey_spp] = numb_prey_spp
#df_meta_ppp[!, :baow_a] = baow_a_store
#df_meta_ppp[!, :sum_R] = sum_R

#df_meta_no_ppp = df_meta_no_ppp[findall(df_meta_no_ppp.Num_obs .> 20),:] # drop rows with 0 body mass

# ==========================================================================================
###### step 4, # cycle through the datasets to run models
# ==========================================================================================

begin

    all_solutions = Matrix{Float64}[]
    t_solution = []

    numb_prey_spp = zeros(Float64, howmanystudies)
    num_extant_prey = zeros(Float64, howmanystudies)
    average_eig = zeros(Float64, howmanystudies)
    maximum_eig = zeros(Float64, howmanystudies)
    baow_eq_density = zeros(Float64, howmanystudies)
    a_average = zeros(Float64, howmanystudies)
    a_median = zeros(Float64, howmanystudies)
    a_max = zeros(Float64, howmanystudies)
    fitted_skew = zeros(Float64, howmanystudies)
    empirical_skew = zeros(Float64, howmanystudies)
    baow_eig = zeros(Float64, howmanystudies)
    sol_retcode = zeros(Int64, howmanystudies)
    sum_r_max = zeros(Float64, howmanystudies)
    sum_prey_dens = zeros(Float64, howmanystudies)
    northsouth = zeros(Float64, howmanystudies)

    unstable_sols = []

    include("BAOW_model.jl")


    mean_or_prey_specific_a = 4 # mean is 1, prey-specific is 2, randomly shuffled a's is 3, just replacing max a is 4

    struct to_pass
        owl_mass::Float64
        d_owl::Float64
        GGE::Float64
        a_owl::Vector{Float64}
        h_owl::Float64
        masses::Vector{Float64}
        r_max::Vector{Float64}
        K::Vector{Float64}
        G::Float64
    end

end
# in this loop, run through all the different diets
for i = 1:355 #howmanystudies
    println(i)

    df_diet = diet_datasets[i]

        # grab number of prey species
        numb_prey_spp[i] = size(df_diet,1)

            # ------------------------------------------
            # now set up and call the ODE
            # ------------------------------------------
            # data drawn from the dataset

            u0 = zeros(Float64,29)
            u0[1:size(df_diet,1)] = df_diet.Density
            u0[29] = 0.56

            masses = zeros(Float64,28)
            masses[1:size(df_diet,1)] = df_diet.PreyMass 

            densities = zeros(Float64,28)
            densities[1:size(df_diet,1)] = df_diet.Density

            K = 5 .* densities
            K[K .== 0] .= mean(K) # gotta add K's to empty species to not divide by 0

            r_max = 0.025 .* masses .^ -0.26 # allometry from Blueweiss 1978 Oecologia
            r_max[isinf.(r_max)] .= 0
            
            tspan = [0 5*3650]

            # make owl mortality allometric
            owl_mass = 550
            #fraction_dry_mass = 0.3
            #d_owl = exp(-2.37)/365 .* (fraction_dry_mass * owl_mass) .^ -0.2 # allometric function from McCoy and Gillooly 2008 ECO LETT

            # using another approach - average lifespan of barn owl is about 4-5 years
            lifespan = 5*365
            d_owl = 1/lifespan # this value seems a little more realistic than the allometric

            a_owl = zeros(Float64,28)
            # pull out the prey specific space clearance rates
            a_owl[1:size(df_diet,1)] = df_diet.prey_a
            # grab the average for the non-zero values
            a_average[i] = mean(a_owl[1:size(df_diet,1)])
            a_median[i] = median(a_owl[1:size(df_diet,1)])

            a_max[i] = maximum(a_owl[1:size(df_diet,1)])
            # here we modify the distribution of space clearance rate in different ways
            if mean_or_prey_specific_a == 1 # in the case of using the mean, replace everything with the mean
                a_owl[1:size(df_diet,1)] .= a_median[i]
            elseif mean_or_prey_specific_a == 3 # in the case of shuffling, just shuffle the order
                a_owl[1:size(df_diet,1)] = shuffle(df_diet.prey_a)
            elseif mean_or_prey_specific_a == 4 # test the effect of the maximum scr
                a_owl[findall(a_owl .== maximum(a_owl))] .= a_median[i]
            end

            # other owl-specific parameters
            GGE = 0.01
            h_owl = 0.02
            G = 0 # refuge density

            p = to_pass(owl_mass,d_owl, GGE, a_owl, h_owl, masses, r_max, K, G)

            prob = ODEProblem(BAOW_model, u0, tspan, p)
            sol_p = solve(prob, RadauIIA5(); saveat=0.1)

            if sol_p.retcode == ReturnCode.Unstable
                sol_p = solve(prob, RadauIIA3(); saveat=0.1)
            end

            if sol_p.retcode == ReturnCode.Unstable
                sol_p = solve(prob, RadauIIA9(); saveat=0.1)
            end

            if sol_p.retcode == ReturnCode.Unstable
                push!(unstable_sols, i)
            end            #DefaultODEAlgorithm
            #Rosenbrock23
            #

            #=
            include("BAOW_model3.jl")
            u0[4] = 0.56
            p = to_pass(owl_mass,d_owl, GGE, a_owl[1:3], h_owl, masses[1:3], r_max[1:3], K[1:3])
            prob = ODEProblem(BAOW_model3, u0[1:4], tspan, p)
            sol_p = solve(prob, Tsit5(); saveat=0.1)
            =#
            push!(all_solutions, Array(sol_p))

            # ------------------------------------------
            # make and save a plot for each simulation
            # ------------------------------------------

            fig = Figure(size = (700,400))
                ax1 = Axis(fig[1,1], title = string(numb_prey_spp," prey species"), xlabel = "Years")
                ax2 = Axis(fig[1,2], title = "Barn Owls", xlabel = "Years")
                ylims!(ax2,[0,10])
            for q in 1:28
                lines!(ax1, sol_p.t, sol_p[q,:])
            end
            #text!(ax1, 1000, 1000, text = string("Number of prey = ",rare_richness))
            lines!(ax2, sol_p.t, sol_p[29,:], label="Owls", color=:black)
            # save plots 
            save(joinpath(plots_dir, "Simulation_$(i).png"),fig)

            # ------------------------------------------
            # linear stability analysis
            # ------------------------------------------

                function BAOW_out(u, p, t)
                    du = similar(u)
                    BAOW_model(du, u, p, t)
                    return du
                end

                eq = nlsolve(
                    u -> BAOW_out(u,p,0.0),
                    sol_p.u[end])

                J = ForwardDiff.jacobian(
                    u -> BAOW_out(u, p, [0.0]),
                    eq.zero)

                realparts = real.(eigvals(J)) # grab the real part
                baow_eig[i] = realparts[29]
                realparts = realparts[realparts .!= 0]
                average_eig[i] = mean(realparts)
                maximum_eig[i] = maximum(realparts)
                baow_eq_density[i] = eq.zero[29]

            # ------------------------------------------
            # check the number of prey extinct
            # ------------------------------------------
            check_extinction = Array(sol_p)

            extinction_vector = vec(any(check_extinction[1:28,:] .< 0.5, dims=2))
            num_low = sum(extinction_vector)
            num_extant_prey[i] = size(df_diet,1) - (num_low - (28 - size(df_diet,1)))

            # ------------------------------------------
            # add up prey productivity

            sum_r_max[i] = sum(r_max .* masses .* (1.0 .- sol_p.u[end][1:28] ./ K))
            sum_prey_dens[i] = sum(sol_p.u[end][1:28])

            # ------------------------------------------
            # estimate the skewness of the scr's
            empirical_skew[i] = a_average[i] - a_median[i]
            # ------------------------------------------
    #t_solution = sol_p.t
end

    if mean_or_prey_specific_a == 1
        df_meta_ppp[!, :average_eig_aa] = average_eig
        df_meta_ppp[!, :maximum_eig_aa] = maximum_eig
        df_meta_ppp[!, :baow_eq_density_aa] = baow_eq_density
        df_meta_ppp[!, :baow_eig_aa] = baow_eig
    elseif mean_or_prey_specific_a == 2
        df_meta_ppp[!, :average_eig_ra] = average_eig
        df_meta_ppp[!, :maximum_eig_ra] = maximum_eig
        df_meta_ppp[!, :baow_eq_density_ra] = baow_eq_density
        df_meta_ppp[!, :baow_eig_ra] = baow_eig
    elseif mean_or_prey_specific_a == 3
        df_meta_ppp[!, :average_eig_sh] = average_eig
        df_meta_ppp[!, :maximum_eig_sh] = maximum_eig
        df_meta_ppp[!, :baow_eq_density_sh] = baow_eq_density
        df_meta_ppp[!, :baow_eig_sh] = baow_eig
    elseif mean_or_prey_specific_a == 4
        df_meta_ppp[!, :average_eig_max] = average_eig
        df_meta_ppp[!, :maximum_eig_max] = maximum_eig
        df_meta_ppp[!, :baow_eq_density_max] = baow_eq_density
        df_meta_ppp[!, :baow_eig_max] = baow_eig
    end

# add some other things to the data set
    #df_meta_ppp[!, :num_extant_prey] = num_extant_prey
    df_meta_ppp[!, :a_average] = a_average
    df_meta_ppp[!, :a_median] = a_median
    df_meta_ppp[!, :a_max] = a_max
    df_meta_ppp[!, :empirical_skew] = empirical_skew
    df_meta_ppp[!, :numb_prey_spp] = numb_prey_spp
    df_meta_ppp[!, :sum_r_max] = sum_r_max
    df_meta_ppp[!, :sum_prey_dens] = sum_prey_dens
    df_meta_ppp[!, :northsouth] = northsouth
    
    df_meta_ppp.northsouth[findall(df_meta_ppp.Latitude .> 0)] .= 1

# add some centered and scale versions of the main predictors
    df_meta_ppp[!, :z_a_average] = zscore(a_average)
    df_meta_ppp[!, :z_a_median] = zscore(a_median)
    df_meta_ppp[!, :z_a_max] = zscore(df_meta_ppp.a_max)
    df_meta_ppp[!, :z_numb_prey_spp] = zscore(numb_prey_spp)
    df_meta_ppp[!, :z_latitude] = zscore(df_meta_ppp.Latitude)

# now just save the dataframe that we have just made
CSV.write("BarnOwl_scrs.csv", df_meta_ppp)
# we can read it back in for more analysis without having to run the whoel thing again
df_meta_ppp = CSV.read("BarnOwl_scrs.csv",DataFrame) # read in previously made file

# check on the effect of small sample size dietx
df_meta_ppp = filter(row -> row.Num_obs > 20, df_meta_ppp)
howmanystudies = size(df_meta_ppp,1)

# somehow the number of observations came out with an uncertain data type, fix this
df_meta_ppp.Num_obs = convert.(Int64, df_meta_ppp.Num_obs)

# what is the range of prey richness?
minimum(df_meta_ppp.numb_prey_spp)
maximum(df_meta_ppp.numb_prey_spp)

# quick helper function to alleviate data type bug
function convert_type(new_x,df_predict_y)
    new_x[!, :prediction] = convert.(Float64, df_predict_y.prediction)
    new_x[!, :lower] = convert.(Float64, df_predict_y.lower)
    new_x[!, :upper] = convert.(Float64, df_predict_y.upper)
return new_x
end

# ====================================================================
# Figure 1 - space clearance rates
# ====================================================================

# plot the a's against the FoRAGE allometry
df_FoRAGE = CSV.read("FoRAGE_db_V5_Dec_20_2024_sources_and_meta.csv",DataFrame) # read in density data
    PredMass = df_FoRAGE.PredatorMass
    FoRAGE_a = df_FoRAGE.Fitted_a

    baow_observed_a = select(df_meta_ppp,:a_average) # pull the a's from df_meta

    include("LogLogRegress.jl")

    
f_scr = Figure()
include("cf_plot_regression2.jl")



begin

f_scr = Figure()

    ax_a = Axis(f_scr[1, 1], xlabel = "Predator body mass (mg)", ylabel = "scr", yscale = log10, xscale = log10)
    Label(f_scr[1, 1, TopLeft()], "A"; fontsize = 16, font = :bold, padding = (5, 0, 0, 5), halign = :left, valign = :top)
    a1 = scatter!(ax_a,PredMass, FoRAGE_a, color = colorgrad[7], alpha=0.8)
    a2 = scatter!(ax_a, repeat([6e5],length(baow_observed_a.a_average)), baow_observed_a.a_average[:].*1e5, color = colorgrad[3], alpha=0.4)
    axislegend(ax_a, [a1, a2], ["Other", "Owls"], position = :rb)

    # plot skewness-scr
    ax_avg_a = Axis(f_scr[1, 2], xlabel = "Prey species", ylabel = "log Average scr")
    Label(f_scr[1, 2, TopLeft()], "B"; fontsize = 16, font = :bold, padding = (5, 0, 0, 5), halign = :left, valign = :top)
    scatter!(ax_avg_a, df_meta_ppp.numb_prey_spp, log.(df_meta_ppp.a_average), color = colorgrad[7], alpha=0.8)

    # plot prey species richness-scr
    ax_diet_scr = Axis(f_scr[2, 1], xlabel = "log Average scr (a)", ylabel = "log Maximum scr")
    Label(f_scr[2, 1, TopLeft()], "C"; fontsize = 16, font = :bold, padding = (5, 0, 0, 5), halign = :left, valign = :top)
    scatter!(log.(df_meta_ppp.a_average), log.(df_meta_ppp.a_max), color = colorgrad[7], alpha=0.8)
    fitted_model, df_predict_y, new_x = LogLogRegress(df_meta_ppp,"a_average","a_max")    
    band!(ax_diet_scr,log.(new_x[:,1]),df_predict_y.lower,df_predict_y.upper, color = (:gray, 0.2))
    rod = lines!(ax_diet_scr,log.(new_x[:,1]), df_predict_y.prediction, linewidth = 2, color = :black)

    # plot max a-scr
    ax_skew_a = Axis(f_scr[2, 2], xlabel = "Prey richness", ylabel = "Maximum scr")
    Label(f_scr[2, 2, TopLeft()], "D"; fontsize = 16, font = :bold, padding = (5, 0, 0, 5), halign = :left, valign = :top)
    scatter!(ax_skew_a, df_meta_ppp.numb_prey_spp, df_meta_ppp.a_max, color = colorgrad[7], alpha=0.8)
    mdl_max_spp = glm(@formula(a_max ~ numb_prey_spp), df_meta_ppp, Gamma(), LogLink())
    #, weights=aweights(df_meta_ppp.Num_obs)
    new_x = DataFrame(numb_prey_spp = range(0, maximum(df_meta_ppp.numb_prey_spp), length=50))
    cf_plot_regression2(new_x,ax_skew_a,mdl_max_spp,"gamma",1)

    f_scr
end

save("Figure1_scr.png",f_scr)

using KernelDensity
colorgrad_kde = cgrad(:managua, 28, categorical = true, scale = :exp)

begin
    ax_a_dist_bystudy = Axis(f_scr[1, 3], xlabel = "scr", ylabel = "Frequency")
    Label(f_scr[1, 3, TopLeft()], "E"; fontsize = 16, font = :bold, padding = (5, 0, 0, 5), halign = :left, valign = :top)
        xlims!(ax_a_dist_bystudy,[0,0.8])
    for i = 1:355
        df_diet = diet_datasets[i]
        numb_spp = size(diet_datasets[i],1)

        d = kde(df_diet.prey_a; bandwidth = 0.001)
        # Normalize so maximum density = 1
        y = d.density ./ maximum(d.density)

        lines!(ax_a_dist_bystudy, d.x, y;
            color = colorgrad_kde[numb_spp], linewidth = 1)
    end

    ax_a_dist = Axis(f_scr[2, 3], xlabel = "scr", ylabel = "Frequency")
        xlims!(ax_a_dist,[0,0.06])
    Label(f_scr[2, 3, TopLeft()], "F"; fontsize = 16, font = :bold, padding = (5, 0, 0, 5), halign = :left, valign = :top)
    hist!(ax_a_dist, df_meta_ppp.a_average, normalization = :pdf, color = colorgrad[7], strokewidth = 1, strokecolor = :white)

    f_scr
end

# here just checking that the regressions on scr with prey richness are not driven by outliers
using RobustModels
model = rlm(@formula(log(a_max) ~ numb_prey_spp), df_meta_ppp, MEstimator{HuberLoss}())
coeftable(model)
density_model1 = lm(@formula(log(a_max) ~ numb_prey_spp), df_meta_ppp)

model = rlm(@formula(log(a_average) ~ numb_prey_spp), df_meta_ppp, MEstimator{HuberLoss}())
coeftable(model)
density_model1 = lm(@formula(log(a_average) ~ numb_prey_spp), df_meta_ppp)

# ====================================================================
# Figure 2 - example dynamics
# ====================================================================

using FileIO
img = load("phylopic_tyto.png")

begin
    
f_dynamics = Figure()

    ax1 = Axis(f_dynamics[1,1], ylabel = "Mammals", xlabel = "Years", 
        xticks = ([0, 3650, 2*3650, 3*3650, 4*3650, 5*3650],["0","10","20","30","40","50"]))
        Label(f_dynamics[1, 1, TopLeft()], "A"; fontsize = 16, font = :bold, padding = (5, 0, 0, 5), halign = :left, valign = :top)
    ax2 = Axis(f_dynamics[1,2], ylabel = "Barn Owls", xlabel = "Years", 
        xticks = ([0, 3650, 2*3650, 3*3650, 4*3650, 5*3650],["0","10","20","30","40","50"]))
        Label(f_dynamics[1, 2, TopLeft()], "B"; fontsize = 16, font = :bold, padding = (5, 0, 0, 5), halign = :left, valign = :top)

    #any(isnan, sol_low)

    # low diversity example
    sol_low = all_solutions[42]
    
        for q in 1:3
            lines!(ax1, t_solution, sol_low[q,:], color = colorgrad[7])
        end
        l1 = lines!(ax2, t_solution, sol_low[29,:], label="Owls", color=colorgrad[7])

    # high diversity example
    sol_high = all_solutions[2]
        for q in 1:13
            lines!(ax1, t_solution, sol_high[q,:], color=colorgrad[3])
        end  
        l2 = lines!(ax2, t_solution, sol_high[29,:], label="Owls", color=colorgrad[3])
        axislegend(ax2, [l1, l2], ["3 prey", "11 prey"], position = :rb)

f_dynamics
end

save("Figure2_dynamics.png",f_dynamics)

# ====================================================================
# Figure 3 - stability
# ====================================================================

color_ra = colorgrad[8]
color_aa = colorgrad[4]
color_sh = colorgrad[2]

begin

f_stability = Figure()

    # first row, prey species richness vs stability
    # panel 1, real scr's
    ax_avg_eig_real = Axis(f_stability[1, 1], title = "Real distribution", xlabel = "Prey richness")
        Label(f_stability[1, 1, TopLeft()], "A"; fontsize = 16, font = :bold, padding = (5, 0, 0, 5), halign = :left, valign = :top)
        ylims!(ax_avg_eig_real,[-0.8,0.1])
    b3 = scatter!(ax_avg_eig_real, df_meta_ppp.numb_prey_spp, df_meta_ppp.average_eig_ra, color = color_ra, alpha=0.8)
    #mdl_eig_spp = lm(@formula(average_eig_ra ~ numb_prey_spp), df_meta_ppp, weights=aweights(df_meta_ppp.Num_obs))
    mdl_eig_spp = lm(@formula(average_eig_ra ~ numb_prey_spp), df_meta_ppp)
    new_x = DataFrame(numb_prey_spp = range(minimum(df_meta_ppp.numb_prey_spp), maximum(df_meta_ppp.numb_prey_spp), length=10))
    cf_plot_regression2(new_x,ax_avg_eig_real,mdl_eig_spp,1)

    #mdl_eig_spp = rlm(@formula(average_eig_ra ~ numb_prey_spp), df_meta_ppp, MEstimator{HuberLoss}())
    #coeftable(mdl_eig_spp)
    #coef(mdl_eig_spp)

    # panel 2, shuffled scr's
    ax_avg_eig_sh = Axis(f_stability[1, 2], title = "Shuffled distribution", xlabel = "Prey richness")
        Label(f_stability[1, 2, TopLeft()], "B"; fontsize = 16, font = :bold, padding = (5, 0, 0, 5), halign = :left, valign = :top)
        ylims!(ax_avg_eig_sh,[-0.8,0.1])
    b3 = scatter!(ax_avg_eig_sh, df_meta_ppp.numb_prey_spp, df_meta_ppp.average_eig_sh, color = color_sh, alpha=0.8)
    mdl_eig_spp = lm(@formula(average_eig_sh ~ numb_prey_spp), df_meta_ppp)
    cf_plot_regression2(new_x,ax_avg_eig_sh,mdl_eig_spp,1)

    #= panel 3, averaged scr's
    ax_avg_eig_avg = Axis(f_stability[1, 3], title = "Max averaged", xlabel = "Prey richness")
        Label(f_stability[1, 3, TopLeft()], "C"; fontsize = 16, font = :bold, padding = (5, 0, 0, 5), halign = :left, valign = :top)
        ylims!(ax_avg_eig_avg,[-0.8,0.1])
    b3 = scatter!(ax_avg_eig_avg, df_meta_ppp.numb_prey_spp, df_meta_ppp.average_eig_max, color = color_aa, alpha=0.8)
    mdl_eig_spp = lm(@formula(average_eig_max ~ numb_prey_spp), df_meta_ppp)
    cf_plot_regression2(new_x,ax_avg_eig_avg,mdl_eig_spp,1)=#

    # panel 3, averaged scr's
    ax_avg_eig_avg = Axis(f_stability[1, 3], title = "Averaged", xlabel = "Prey richness")
        Label(f_stability[1,3, TopLeft()], "D"; fontsize = 16, font = :bold, padding = (5, 0, 0, 5), halign = :left, valign = :top)
        ylims!(ax_avg_eig_avg,[-0.8,0.1])
    b3 = scatter!(ax_avg_eig_avg, df_meta_ppp.numb_prey_spp, df_meta_ppp.average_eig_aa, color = color_aa, alpha=0.8)
    mdl_eig_spp = lm(@formula(average_eig_aa ~ numb_prey_spp), df_meta_ppp)
    cf_plot_regression2(new_x,ax_avg_eig_avg,mdl_eig_spp,1)

    # second row, average scr vs stability
    # panel 1, real scr's
    ax_scr_avg = Axis(f_stability[2, 1], xlabel = "Average scr", ylabel = "Average eigenvalue")
        Label(f_stability[2, 1, TopLeft()], "D"; fontsize = 16, font = :bold, padding = (5, 0, 0, 5), halign = :left, valign = :top)
        ylims!(ax_scr_avg,[-0.8,0.1])
    scatter!(ax_scr_avg, df_meta_ppp.a_average, df_meta_ppp.average_eig_ra, color = color_ra, alpha=0.8)
    mdl_eig_scr = lm(@formula(average_eig_ra ~ a_average), df_meta_ppp)
    new_x = DataFrame(a_average = range(minimum(df_meta_ppp.a_average), maximum(df_meta_ppp.a_average), length=10))
    cf_plot_regression2(new_x,ax_scr_avg,mdl_eig_scr,1)

    # panel 2, shuffled scr's
    ax_scr_avg_sh = Axis(f_stability[2, 2], xlabel = "Average scr")
        Label(f_stability[2, 2, TopLeft()], "E"; fontsize = 16, font = :bold, padding = (5, 0, 0, 5), halign = :left, valign = :top)
        ylims!(ax_scr_avg_sh,[-0.8,0.1])
    scatter!(ax_scr_avg_sh, df_meta_ppp.a_average, df_meta_ppp.average_eig_sh, color = color_sh, alpha=0.8)
    mdl_eig_scr = lm(@formula(average_eig_sh ~ a_average), df_meta_ppp)
    cf_plot_regression2(new_x,ax_scr_avg_sh,mdl_eig_scr,1)

    # panel 3, averaged scr's
    ax_scr_avg_avg = Axis(f_stability[2, 3], xlabel = "Average scr")
        Label(f_stability[2, 3, TopLeft()], "F"; fontsize = 16, font = :bold, padding = (5, 0, 0, 5), halign = :left, valign = :top)
        #ylims!(ax_scr_avg_avg,[-0.8,0.1])
    scatter!(ax_scr_avg_avg, df_meta_ppp.a_average, df_meta_ppp.average_eig_aa, color = color_aa, alpha=0.8)
    mdl_eig_scr = lm(@formula(average_eig_aa ~ a_average), df_meta_ppp)
    cf_plot_regression2(new_x,ax_scr_avg_avg,mdl_eig_scr,1)


    # third row, max scr vs stability
    # panel 1, real scr's
    ax_max_eig = Axis(f_stability[3, 1], xlabel = "Max scr")
        Label(f_stability[3, 1, TopLeft()], "G"; fontsize = 16, font = :bold, padding = (5, 0, 0, 5), halign = :left, valign = :top)
        ylims!(ax_max_eig,[-0.8,0.1])
    scatter!(ax_max_eig, df_meta_ppp.a_max, df_meta_ppp.average_eig_ra, color = color_ra, alpha=0.8)
    new_x = DataFrame(a_max = range(minimum(df_meta_ppp.a_max), maximum(df_meta_ppp.a_max), length=10))
    mdl_eig_max = lm(@formula(average_eig_ra ~ a_max), df_meta_ppp)
    cf_plot_regression2(new_x,ax_max_eig,mdl_eig_max,1)


    ax_max_eig_sh = Axis(f_stability[3, 2], xlabel = "Max scr")
        Label(f_stability[3, 2, TopLeft()], "H"; fontsize = 16, font = :bold, padding = (5, 0, 0, 5), halign = :left, valign = :top)
        ylims!(ax_max_eig_sh,[-0.8,0.1])
    scatter!(ax_max_eig_sh, df_meta_ppp.a_max, df_meta_ppp.average_eig_sh, color = color_sh, alpha=0.8)
    mdl_eig_max = lm(@formula(average_eig_sh ~ a_max), df_meta_ppp)
    cf_plot_regression2(new_x,ax_max_eig_sh,mdl_eig_max,1)

    ax_max_eig_avg = Axis(f_stability[3, 3], xlabel = "Max scr")
        Label(f_stability[3, 3, TopLeft()], "I"; fontsize = 16, font = :bold, padding = (5, 0, 0, 5), halign = :left, valign = :top)
        ylims!(ax_max_eig_avg,[-0.8,0.1])
    scatter!(ax_max_eig_avg, df_meta_ppp.a_max, df_meta_ppp.average_eig_aa, color = color_aa, alpha=0.8)
    mdl_eig_max = lm(@formula(average_eig_aa ~ a_max), df_meta_ppp)
    cf_plot_regression2(new_x,ax_max_eig_avg,mdl_eig_max,1)

f_stability

end
save("Figure3_stability.png",f_stability)


# test for a difference in relationship between real and shuffled
begin
df_ra = DataFrame(Avg_eig = df_meta_ppp.average_eig_ra)
df_ra[!,:NumbPrey] = df_meta_ppp.numb_prey_spp
df_ra[!,:Max_a] = df_meta_ppp.a_max
df_ra[!,:Avg_a] = df_meta_ppp.a_average
df_ra[!,:type] = repeat([1],howmanystudies)
df_sh = DataFrame(Avg_eig = df_meta_ppp.average_eig_sh)
df_sh[!,:NumbPrey] = df_meta_ppp.numb_prey_spp
df_sh[!,:Max_a] = df_meta_ppp.a_max
df_sh[!,:Avg_a] = df_meta_ppp.a_average
df_sh[!,:type] = repeat([2],howmanystudies)

df_test = append!(df_ra, df_sh)
end

density_model1 = lm(@formula(Avg_eig ~ NumbPrey * type), df_test)
density_model1 = lm(@formula(Avg_eig ~ Max_a * type), df_test)
density_model1 = lm(@formula(Avg_eig ~ Avg_a * type), df_test)


# do a multiple regression test for predictors of stability
density_model1 = lm(@formula(average_eig_ra ~ numb_prey_spp + a_average + a_max), df_meta_ppp)

density_model1 = lm(@formula(average_eig_ra ~ z_numb_prey_spp + z_a_average + z_a_max), df_meta_ppp)
density_model1 = lm(@formula(average_eig_aa ~ z_numb_prey_spp + z_a_average + z_a_max), df_meta_ppp)
density_model1 = lm(@formula(average_eig_sh ~ z_numb_prey_spp + z_a_average + z_a_max), df_meta_ppp)

density_model1 = lm(@formula(average_eig_ra ~ z_numb_prey_spp + z_a_average + z_a_max), df_meta_ppp)




density_model1 = lm(@formula(average_eig_ra ~ z_numb_prey_spp + z_a_average + z_a_max + z_numb_prey_spp*z_a_average + z_numb_prey_spp*z_a_max + z_numb_prey_spp*z_a_max*z_a_average), df_meta_ppp)
density_model1 = lm(@formula(average_eig_ra ~ z_numb_prey_spp + z_a_average + z_a_max + z_numb_prey_spp*z_a_average + z_numb_prey_spp*z_a_max*z_a_average), df_meta_ppp)

# ====================================================================
# Figure 4 - barn owl density
# ====================================================================

# set up a Holling disc equation to fit to the prey richness - baow eq density data
@. model(x, p) = p[1]*x / (1 + p[1]*p[2]*x)
p0 = [0.5, 1/10] # starting values
lower_p = [0.0; 1/15]
upper_p = [10; 1/2]
xrange = LinRange(0, maximum(df_meta_ppp.numb_prey_spp), 30)

begin

f_density = Figure()

    # first panel, prey richness
    ax_prey_dens = Axis(f_density[1, 1], xlabel = "Prey richness", ylabel = "Barn owl density")
        #ylims!(ax_prey_dens,[0,13])
        b1 = scatter!(ax_prey_dens, df_meta_ppp.numb_prey_spp, df_meta_ppp.baow_eq_density_aa, color = color_aa, alpha=0.8)
        b2 = scatter!(ax_prey_dens, df_meta_ppp.numb_prey_spp, df_meta_ppp.baow_eq_density_sh, color = color_sh, alpha=0.8)
        b3 = scatter!(ax_prey_dens, df_meta_ppp.numb_prey_spp, df_meta_ppp.baow_eq_density_ra, color = color_ra, alpha=0.8)
        Label(f_density[1, 1, TopLeft()], "A"; fontsize = 16, font = :bold, padding = (5, 0, 0, 5), halign = :left, valign = :top)
            axislegend(ax_prey_dens, [b3, b2, b1], ["Real", "Shuffled", "Averaged"], position = :rt)

        fit = curve_fit(model, df_meta_ppp.numb_prey_spp, df_meta_ppp.baow_eq_density_ra, p0; lower = lower_p, upper = upper_p)
        y_fit = model(xrange, fit.param)
        lines!(ax_prey_dens, xrange, y_fit, color=color_ra, label="", linewidth=2)

        fit = curve_fit(model, df_meta_ppp.numb_prey_spp, df_meta_ppp.baow_eq_density_sh, p0; lower = lower_p, upper = upper_p)
        y_fit = model(xrange, fit.param)
        lines!(ax_prey_dens, xrange, y_fit, color=color_sh, label="", linewidth=2)

        fit = curve_fit(model, df_meta_ppp.numb_prey_spp, df_meta_ppp.baow_eq_density_aa, p0; lower = lower_p, upper = upper_p)
        y_fit = model(xrange, fit.param)
        lines!(ax_prey_dens, xrange, y_fit, color=color_aa, label="", linewidth=2)

    #= second panel, average scrs
    ax_avg_dens = Axis(f_density[1, 2], xlabel = "Average scr")
        #ylims!(ax_avg_dens,[0,13])
    scatter!(ax_avg_dens, df_meta_ppp.a_average, df_meta_ppp.baow_eq_density_aa, color = color_aa, alpha=0.8)
    scatter!(ax_avg_dens, df_meta_ppp.a_average, df_meta_ppp.baow_eq_density_sh, color = color_sh, alpha=0.8)
    scatter!(ax_avg_dens, df_meta_ppp.a_average, df_meta_ppp.baow_eq_density_ra, color = color_ra, alpha=0.8)
        text!(ax_avg_dens,0, 12, text = "B")

    # third panel, max scrs
    ax_max_dens = Axis(f_density[1, 3], xlabel = "Maximum scr")
        #ylims!(ax_avg_dens,[0,13])
    b1 = scatter!(ax_max_dens, df_meta_ppp.a_max, df_meta_ppp.baow_eq_density_aa, color = color_aa, alpha=0.8)
    b2 = scatter!(ax_max_dens, df_meta_ppp.a_max, df_meta_ppp.baow_eq_density_sh, color = color_sh, alpha=0.8)
    b3 = scatter!(ax_max_dens, df_meta_ppp.a_max, df_meta_ppp.baow_eq_density_ra, color = color_ra, alpha=0.8)
        text!(ax_max_dens,0, 12, text = "C")
    axislegend(ax_max_dens, [b3, b2, b1], ["Real", "Shuffled", "Averaged"], position = :rt)=#


    # partial regression of prey richness on abundance
    yreg = lm(@formula(baow_eq_density_ra ~ a_average), df_meta_ppp)
    xreg = lm(@formula(log(numb_prey_spp) ~ a_average), df_meta_ppp)

    yresids = df_meta_ppp.baow_eq_density_ra - predict(yreg)
    xresids = log.(df_meta_ppp.numb_prey_spp) - predict(xreg)

    df = DataFrame(xresids = xresids, yresids = yresids)
    partialreg = lm(@formula(yresids ~ xresids), df)

    new_x = DataFrame(xresids = range(minimum(xresids), maximum(xresids), length=10))
    df_predict_y = predict(partialreg, new_x, interval=:confidence, level=0.95)
    df_predict_y[!, :prediction] = convert.(Float64, df_predict_y.prediction)
    df_predict_y[!, :lower] = convert.(Float64, df_predict_y.lower)
    df_predict_y[!, :upper] = convert.(Float64, df_predict_y.upper)

    ax_part_prey = Axis(f_density[1, 2], xlabel = "Partial residual prey richness", ylabel="Partial residual owl abundance")
    band!(ax_part_prey, new_x.xresids, df_predict_y.lower, df_predict_y.upper, color = color_ra, alpha = 0.5)
    scatter!(ax_part_prey, xresids, yresids, color = color_ra)
    lines!(ax_part_prey, new_x.xresids, df_predict_y.prediction, color=color_ra, linewidth=2)
        Label(f_density[1, 2, TopLeft()], "B"; fontsize = 16, font = :bold, padding = (5, 0, 0, 5), halign = :left, valign = :top)



    # partial regression of avearge a on abundance
    yreg = lm(@formula(baow_eq_density_ra ~ numb_prey_spp), df_meta_ppp)
    xreg = lm(@formula(log(a_average) ~ numb_prey_spp), df_meta_ppp)

    yresids = df_meta_ppp.baow_eq_density_ra - predict(yreg)
    xresids = log.(df_meta_ppp.a_average) - predict(xreg)

    df = DataFrame(xresids = xresids, yresids = yresids)
    partialreg = lm(@formula(yresids ~ xresids), df)

    new_x = DataFrame(xresids = range(minimum(xresids), maximum(xresids), length=10))
    df_predict_y = predict(partialreg, new_x, interval=:confidence, level=0.95)
    df_predict_y[!, :prediction] = convert.(Float64, df_predict_y.prediction)
    df_predict_y[!, :lower] = convert.(Float64, df_predict_y.lower)
    df_predict_y[!, :upper] = convert.(Float64, df_predict_y.upper)

    ax_part_prey = Axis(f_density[1, 3], xlabel = "Partial residual average scr", ylabel="Partial residual owl abundance")
    band!(ax_part_prey, new_x.xresids, df_predict_y.lower, df_predict_y.upper, color = color_ra, alpha = 0.5)
    scatter!(ax_part_prey, xresids, yresids, color = color_ra)
    lines!(ax_part_prey, new_x.xresids, df_predict_y.prediction, color=color_ra, linewidth=2)
        Label(f_density[1, 3, TopLeft()], "C"; fontsize = 16, font = :bold, padding = (5, 0, 0, 5), halign = :left, valign = :top)



f_density
end

    save("Figure4_density.png",f_density)


# test for offset in ra-sh with convenience function
    include("bootstrap_test_differences.jl")
    diffs1,diffs2 = bootstrap_test_differences(df_meta_ppp.numb_prey_spp,df_meta_ppp.baow_eq_density_ra,df_meta_ppp.baow_eq_density_sh,200,p0,lower_p,upper_p)
    ci = quantile(diffs1, [0.025, 0.975])
    ci = quantile(diffs2, [0.025, 0.975])

# test for offset in ra-sh with convenience function
    diffs1,diffs2 = bootstrap_test_differences(df_meta_ppp.numb_prey_spp,df_meta_ppp.baow_eq_density_sh,df_meta_ppp.baow_eq_density_aa,200,p0,lower_p,upper_p)
    ci = quantile(diffs1, [0.025, 0.975])
    ci = quantile(diffs2, [0.025, 0.975])

# test for offset in ra-sh with convenience function
    diffs1,diffs2 = bootstrap_test_differences(df_meta_ppp.numb_prey_spp,df_meta_ppp.baow_eq_density_ra,df_meta_ppp.baow_eq_density_aa,200,p0,lower_p,upper_p)
    ci = quantile(diffs1, [0.025, 0.975])
    ci = quantile(diffs2, [0.025, 0.975])

    
#=
@. model(x, p) = p[1] / x
p0 = [0.5] # starting values
lower_p = [0.0]
upper_p = [10.0]
xrange = LinRange(0, maximum(df_meta_ppp.a_average), 30)
fit = curve_fit(model, df_meta_ppp.a_average, df_meta_ppp.baow_eq_density_sh, p0; lower = lower_p, upper = upper_p)

f_test = Figure()
    ax_test = Axis(f_test[1, 1], xlabel = "Maximum scr")
        #ylims!(ax_avg_dens,[0,13])
    b1 = scatter!(ax_test, df_meta_ppp.a_max, df_meta_ppp.baow_eq_density_sh, color = color_sh, alpha=0.8)
        y_fit = model(xrange, fit.param)
        lines!(ax_test, xrange, y_fit, color=color_sh, label="", linewidth=2)


fit = curve_fit(model, df_meta_ppp.numb_prey_spp, df_meta_ppp.baow_eq_density_aa, p0; lower = lower_p, upper = upper_p)
param = fit.param
# or coef(fit)
cis = confidence_interval(fit, 0.05)
=#

density_model1 = lm(@formula(baow_eq_density_ra ~ z_numb_prey_spp + z_a_average + z_a_max), df_meta_ppp)


vif(density_model1)

    density_model1 = lm(@formula(baow_eq_density_ra ~ z_numb_prey_spp + z_a_average + z_empirical_skew + z_latitude), df_meta_ppp)
    density_model1 = lm(@formula(baow_eq_density_ra ~ numb_prey_spp), df_meta_ppp)
    density_model1 = lm(@formula(baow_eq_density_ra ~ a_average), df_meta_ppp)
    density_model1 = lm(@formula(baow_eq_density_ra ~ empirical_skew), df_meta_ppp)
    density_model1 = lm(@formula(baow_eq_density_ra ~ Latitude), df_meta_ppp)


    density_model1 = lm(@formula(average_eig_ra ~ numb_prey_spp), df_meta_ppp)
    density_model1 = lm(@formula(average_eig_sh ~ numb_prey_spp), df_meta_ppp)
    density_model1 = lm(@formula(average_eig_aa ~ numb_prey_spp), df_meta_ppp)

    density_model1 = lm(@formula(average_eig_ra ~ a_average), df_meta_ppp)
    #density_model1 = lm(@formula(average_eig_ra ~ a_max), df_meta_ppp)
    density_model1 = lm(@formula(average_eig_sh ~ a_average), df_meta_ppp)
    density_model1 = lm(@formula(average_eig_aa ~ a_average), df_meta_ppp)

    density_model1 = lm(@formula(average_eig_ra ~ empirical_skew), df_meta_ppp)
    density_model1 = lm(@formula(average_eig_sh ~ empirical_skew), df_meta_ppp)
    density_model1 = lm(@formula(average_eig_aa ~ empirical_skew), df_meta_ppp)

    density_model1 = lm(@formula(a_max ~ empirical_skew), df_meta_ppp)

    density_model1 = lm(@formula(average_eig_aa ~ empirical_skew), df_meta_ppp)

    density_model1 = lm(@formula(average_eig_sh ~ numb_prey_spp * a_average * empirical_skew), df_meta_ppp)
    density_model1 = lm(@formula(average_eig_ra ~ numb_prey_spp * a_average * empirical_skew), df_meta_ppp)
    density_model1 = lm(@formula(average_eig_aa ~ numb_prey_spp * a_average * empirical_skew), df_meta_ppp)

    density_model1 = lm(@formula(average_eig_ra ~ numb_prey_spp * empirical_skew), df_meta_ppp)
    density_model1 = lm(@formula(average_eig_ra ~ numb_prey_spp * a_average), df_meta_ppp)

# ====================================================================
# Figure 5 - assess what prey body sizes tend to have higher interaction strengths
# ====================================================================

begin

    # go through the data sets and pull out the max a and the corresponding body mass
    mass_max = zeros(Float64, howmanystudies)
    a_max = zeros(Float64, howmanystudies)

    for i = 1:howmanystudies
        println(i)
        df_diet = diet_datasets[i]
        a_max[i] = findmax(df_diet.prey_a)[1]
        mass_max[i] = df_diet.PreyMass[findmax(df_diet.prey_a)[2]]
    end

    # open a figure and plot it as a histogram of the masses that had the highest a
    f_mass = Figure()
        ax_hist1 = Axis(f_mass[1, 1], xlabel = "log10 Body mass of prey (g)", ylabel = "Frequency",
            yticks = [])
        hist!(ax_hist1, log10.(df_baow.PreyMass), normalization = :pdf, color = colorgrad[7], strokewidth = 1, strokecolor = :white)

        #ax_hist2 = Axis(f_mass[1, 2], xlabel = "log10 Body mass of prey (g)", ylabel = "Frequency")
        hist!(ax_hist1, log10.(mass_max), offset = -1.5, normalization = :pdf, color = colorgrad[3], strokewidth = 1, strokecolor = :white)

        text!(ax_hist1, 1.8, 0.7, text = "All mammal prey")
        text!(ax_hist1, 1.2, -0.6, text = "Highest IS prey")

f_mass
end

save("Figure5_mass.png",f_mass)

# ====================================================================
# Figure 6 - latitude effects 
# ====================================================================

begin

f_latitude = Figure()

    # prey base vs latitude
    ax_diet_lat = Axis(f_latitude[1, 1], xlabel = "Latitude", ylabel = "Prey base richness")
    scatter!(abs.(df_meta_ppp.Latitude), df_meta_ppp.RERichness, color = colorgrad[7], alpha=0.8)

    mdl_diet_lat = lm(@formula(RERichness ~ abs(Latitude)), df_meta_ppp)
    new_x = DataFrame(Latitude = range(0, maximum(abs.(df_meta_ppp.Latitude)), length=10))
    cf_plot_regression(new_x,ax_diet_lat,mdl_diet_lat)

    # prey base vs diet species richness
    ax_diet_prey = Axis(f_latitude[1, 2], ylabel = "Prey base richness", xlabel = "Diet richness")
    scatter!(df_meta_ppp.numb_prey_spp, df_meta_ppp.RERichness, color = colorgrad[7], alpha=0.8)

    mdl_diet_prey = lm(@formula(RERichness ~ numb_prey_spp), df_meta_ppp)
    new_x = DataFrame(numb_prey_spp = range(minimum(df_meta_ppp.numb_prey_spp), maximum(df_meta_ppp.numb_prey_spp), length=10))
    cf_plot_regression(new_x,ax_diet_prey,mdl_diet_prey)

    # diet species richness vs latitude
    ax_prey_lat = Axis(f_latitude[2, 1], xlabel = "Latitude", ylabel = "Diet richness")
    scatter!(abs.(df_meta_ppp.Latitude), df_meta_ppp.numb_prey_spp, color = colorgrad[7], alpha=0.8)

    mdl_diet_lat = lm(@formula(numb_prey_spp ~ abs(Latitude)), df_meta_ppp)
    new_x = DataFrame(Latitude = range(0, maximum(abs.(df_meta_ppp.Latitude)), length=10))
    cf_plot_regression(new_x,ax_prey_lat,mdl_diet_lat)

    # average eigenvalue vs latitude
    ax_peig_lat = Axis(f_latitude[2, 2], xlabel = "Latitude", ylabel = "Average eigenvalue")
    scatter!(ax_peig_lat, abs.(df_meta_ppp.Latitude), df_meta_ppp.average_eig_ra, color = colorgrad[7], alpha=0.8)

    mdl_eig_lat = lm(@formula(average_eig_ra ~ abs(Latitude)), df_meta_ppp)
    new_x = DataFrame(Latitude = range(0, maximum(abs.(df_meta_ppp.Latitude)), length=10))
    cf_plot_regression(new_x,ax_peig_lat,mdl_eig_lat)

f_latitude
end
    
save("Figure6_latitude.png",f_latitude)

mdl_diet_lat = lm(@formula(numb_prey_spp ~ abs(Latitude) * northsouth), df_meta_ppp)
# no indication of a difference between northern and southern hemisphere

mdl_diet_lat = lm(@formula(average_eig_ra ~ abs(Latitude) * numb_prey_spp), df_meta_ppp)

# ====================================================================
# add up mammal productivity
# ====================================================================

density_model1 = lm(@formula(baow_eq_density_ra ~ sum_r_max), df_meta_ppp)

f_productivity = Figure()
    ax_prod = Axis(f_productivity[1, 1], xlabel = "Total productivity", ylabel = "Barn owl abundance")
        ylims!(ax_lat_stability,[-0.8,0.1])
    scatter!(ax_prod, df_meta_ppp.numb_prey_spp, df_meta_ppp.baow_eq_density_ra, color = color_ra, alpha=0.9)
sum_r_max


##################################

WhichDataSet =1

fig = Figure(size = (1000,700))
    ax1 = Axis(fig[1,1], title = string(rare_richness," prey species"))
    ax2 = Axis(fig[1,2],title = "Barn Owls")

for i in 1:12
    lines!(ax1, t_solution, all_solutions[WhichDataSet][i,:])
end
text!(ax1, 1000, 500, text = string("Number of prey = ",rare_richness))

lines!(ax2, sol_p.t, sol_p[13,:], label="Owls", color=:black)
fig



# drop every row below the 20 prey cut-off
df_meta2 = df_meta[findall(df_meta.Num_obs .> 20),:] # drop rows with 0 body mass

# drop every row where the prey count was 0 (occur when there are few mammals in the diet)
df_meta2 = df_meta2[findall(df_meta2.numb_prey .> 0),:] # drop rows with 0 body mass


# ====================================================================
# make the diversity-scr figure
# ====================================================================

# open up a figure, set up diet-diversity panel
f_diet_div = Figure()
    ax_diet_div = Axis(f_diet_div[1, 1], xlabel = "Diet richness", ylabel = "Diet entropy")
    scatter!(df_meta2.DietRichness_rare, df_meta2.ShannEnt_rare, color = :black, alpha=0.1)

    df_meta2_no_ppp = dropmissing(df_meta2,:PreyPerPellet)

    scatter!(df_meta2_no_ppp.DietRichness_rare, df_meta2_no_ppp.ShannEnt_rare;
    color = df_meta2_no_ppp.baow_a,
    colormap = :viridis)

    Colorbar(f_diet_div[1,2], limits=extrema(df_meta2_no_ppp.baow_a), colormap=:viridis)

    # plot the maximum entropy onto the palette
    ext = round.(extrema(df_meta2_no_ppp.DietRichness_rare), digits = 0)
    richness_list = collect(ext[1]:ext[2])
    maxentropy = zeros(Float64,length(richness_list))

    for i = 1:length(richness_list)
        freqs = fill(20/richness_list[i],i)./20
        maxentropy[i] = -sum(freqs .* log.(freqs))
    end

    lines!(ax_diet_div, richness_list, maxentropy, color = :black)



# ====================================================================
# test for effects on scr
# ====================================================================

# do single effects
density_model1 = lm(@formula(baow_a ~ numb_prey_spp), df_meta_scr)
density_model1 = lm(@formula(baow_a ~ RERichness), df_meta_scr)
density_model1 = lm(@formula(baow_a ~ RaptorRichness), df_meta_scr)
density_model1 = lm(@formula(baow_a ~ ecozone), df_meta_scr)
density_model1 = lm(@formula(baow_a ~ ShannEnt_rare), df_meta_scr)
density_model1 = lm(@formula(baow_a ~ obs_largest_prey_freq), df_meta_scr)
density_model1 = lm(@formula(baow_a ~ FreqBirds), df_meta_scr)


density_model1 = lm(@formula(baow_a ~ numb_prey_spp * RaptorRichness * obs_largest_prey_freq), df_meta2)
r2(density_model1)

density_model1 = lm(@formula(baow_a ~ ShannEnt_rare + RERichness + obs_largest_prey_freq), df_meta2)
r2(density_model1)

density_model1 = lm(@formula(ShannEnt_rare ~ numb_prey_spp), df_meta2)

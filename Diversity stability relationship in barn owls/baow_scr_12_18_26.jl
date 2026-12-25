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
    include("cf_plot_regression.jl")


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
###### step 4, # cycle through the datasets to generate ranks, slopes, and diversity metrics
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

    include("BAOW_model.jl")

    mean_or_prey_specific_a = 2 # mean is 1, prey-specific is 2, randomly shuffled a's is 3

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
            # in the case of using the mean, replace everything with the mean
            if mean_or_prey_specific_a == 1
                a_owl[1:size(df_diet,1)] .= a_median[i]
            elseif mean_or_prey_specific_a == 3
                a_owl[1:size(df_diet,1)] = shuffle(df_diet.prey_a)
            end

            # other owl-specific parameters
            GGE = 0.01
            h_owl = 0.02
            G = 0 # refuge density

            p = to_pass(owl_mass,d_owl, GGE, a_owl, h_owl, masses, r_max, K, G)

            prob = ODEProblem(BAOW_model, u0, tspan, p)
            sol_p = solve(prob, RadauIIA5(); saveat=0.1)

            #if sol_p.retcode == 7
                #sol_p = solve(prob, RadauIIA9(); saveat=0.1)
            #end

            #sol_retcode[i] = sol_p.retcode[1]
            #DefaultODEAlgorithm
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
            
            #= first try fitting a lognormal, which only works if spp > 1
            if numb_prey_spp[i] > 1
                d = fit(LogNormal,df_diet.prey_a)
                μ, σ = params(d)
                fitted_skew[i] = (exp(σ^2)+2)*sqrt(exp(σ^2-1))
            end=#
            # then just do an empirical estimate
            empirical_skew[i] = a_average[i] - a_median[i]
            # ------------------------------------------
    #t_solution = sol_p.t
end

    if mean_or_prey_specific_a == 1
        df_meta_ppp[!, :average_eig_aa] = average_eig
        df_meta_ppp[!, :maximum_eig_aa] = maximum_eig
        df_meta_ppp[!, :baow_eq_density_aa] = baow_eq_density
        df_meta_ppp[!, :baow_eig_aa] = baow_eig
    elseif mean_or_prey_specific_a ==2
        df_meta_ppp[!, :average_eig_ra] = average_eig
        df_meta_ppp[!, :maximum_eig_ra] = maximum_eig
        df_meta_ppp[!, :baow_eq_density_ra] = baow_eq_density
        df_meta_ppp[!, :baow_eig_ra] = baow_eig
    elseif mean_or_prey_specific_a ==3
        df_meta_ppp[!, :average_eig_sh] = average_eig
        df_meta_ppp[!, :maximum_eig_sh] = maximum_eig
        df_meta_ppp[!, :baow_eq_density_sh] = baow_eq_density
        df_meta_ppp[!, :baow_eig_sh] = baow_eig
    end

# add some other things to the data set
    #df_meta_ppp[!, :num_extant_prey] = num_extant_prey
    df_meta_ppp[!, :a_average] = a_average
    df_meta_ppp[!, :a_median] = a_median
    df_meta_ppp[!, :a_max] = a_max
    df_meta_ppp[!, :empirical_skew] = empirical_skew
    df_meta_ppp[!, :numb_prey_spp] = numb_prey_spp
    df_meta_ppp[!, :sum_r_max] = sum_r_max
    df_meta_ppp[!, :northsouth] = northsouth
    
    df_meta_ppp.northsouth[findall(df_meta_ppp.Latitude .> 0)] .= 1

# add some centered and scale versions of the main predictors
    df_meta_ppp[!, :z_a_average] = zscore(a_average)
    df_meta_ppp[!, :z_a_median] = zscore(a_median)
    df_meta_ppp[!, :z_a_max] = zscore(df_meta_ppp.a_max)
    df_meta_ppp[!, :z_numb_prey_spp] = zscore(numb_prey_spp)
    df_meta_ppp[!, :z_latitude] = zscore(df_meta_ppp.Latitude)



CSV.write("BarnOwl_scrs.csv", df_meta_ppp)
df_meta_ppp = CSV.read("BarnOwl_scrs.csv",DataFrame) # read in previously made file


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
begin

f_scr = Figure()

    ax_a = Axis(f_scr[1, 1], xlabel = "Predator body mass (mg)", ylabel = "scr (m^2 per pred per day)", yscale = log10, xscale = log10)
    a1 = scatter!(ax_a,PredMass, FoRAGE_a, color = colorgrad[7], alpha=0.8)
    a2 = scatter!(ax_a, repeat([6e5],length(baow_observed_a.a_average)), baow_observed_a.a_average[:].*1e5, color = colorgrad[3], alpha=0.4)
    axislegend(ax_a, [a1, a2], ["Other spp", "Barn Owls"], position = :lt)

    # plot skewness-scr
    ax_skew_a = Axis(f_scr[1, 2], xlabel = "Prey species", ylabel = "log Average scr (a)")
    scatter!(ax_skew_a, df_meta_ppp.numb_prey_spp, log.(df_meta_ppp.a_average), color = colorgrad[7], alpha=0.8)

    # plot prey species richness-scr
    ax_diet_scr = Axis(f_scr[2, 1], xlabel = "log Average scr (a)", ylabel = "log Maximum a")
    scatter!(log.(df_meta_ppp.a_average), log.(df_meta_ppp.a_max), color = colorgrad[7], alpha=0.8)
    fitted_model, df_predict_y, new_x = LogLogRegress(df_meta_ppp,"a_average","a_max")    
    band!(ax_diet_scr,log.(new_x[:,1]),df_predict_y.lower,df_predict_y.upper, color = (:gray, 0.2))
    rod = lines!(ax_diet_scr,log.(new_x[:,1]), df_predict_y.prediction, linewidth = 2, color = :black)

    # plot skewness-scr
    ax_skew_a = Axis(f_scr[2, 2], xlabel = "Prey species", ylabel = "log Maximum a")
    scatter!(ax_skew_a, df_meta_ppp.numb_prey_spp, df_meta_ppp.a_max, color = colorgrad[7], alpha=0.8)
    mdl_max_spp = lm(@formula(a_max ~ numb_prey_spp), df_meta_ppp)
    new_x = DataFrame(numb_prey_spp = range(0, maximum(df_meta_ppp.numb_prey_spp), length=10))
    cf_plot_regression(new_x,ax_skew_a,mdl_max_spp)

    # plot skewness-scr
    #ax_skew_a = Axis(f_scr[1, 3], xlabel = "Prey species", ylabel = "log Maximum a")
    #scatter!(ax_skew_a, df_meta_ppp.numb_prey_spp, log.(df_meta_ppp.a_max), color = colorgrad[7], alpha=0.8)
    #scatter!(ax_skew_a, df_meta_ppp.numb_prey_spp, log.(df_meta_ppp.a_average), color=df_meta_ppp.ShannEnt_rare, colormap=:viridis)

    #=for (g, c) in zip(unique(df_meta_ppp.Continent), [:black, :blue, :red, :purple, :green, :yellow])
        idx = df_meta_ppp.Continent .== g
        scatter!(ax_skew_a, df_meta_ppp.numb_prey_spp[idx], df_meta_ppp.a_average[idx], color=c, label=g)
    end=#
    
    f_scr
end

    save("Figure1_scr.png",f_scr)


    using RobustModels
    model = rlm(@formula(log(a_max) ~ numb_prey_spp), df_meta_ppp, MEstimator{HuberLoss}())
    coeftable(model)
    density_model1 = lm(@formula(log(a_max) ~ numb_prey_spp), df_meta_ppp)


    model = rlm(@formula(log(a_average) ~ numb_prey_spp), df_meta_ppp, MEstimator{HuberLoss}())
    coeftable(model)
    density_model1 = lm(@formula(log(a_average) ~ numb_prey_spp), df_meta_ppp)



    density_model1 = lm(@formula(log(a_max) ~ log(a_average)), df_meta_ppp)

    

# ====================================================================
# Figure 5 - latitude effects 
# ====================================================================

begin

f_latitude = Figure()

    # regression model - prey base vs latitude
    ax_diet_lat = Axis(f_latitude[1, 1], xlabel = "Latitude", ylabel = "Prey base richness")
    scatter!(abs.(df_meta_ppp.Latitude), df_meta_ppp.RERichness, color = colorgrad[7], alpha=0.5)

    mdl_diet_lat = lm(@formula(RERichness ~ abs(Latitude)), df_meta_ppp)
    new_x = DataFrame(Latitude = range(0, maximum(abs.(df_meta_ppp.Latitude)), length=10))
    cf_plot_regression(new_x,ax_diet_lat,mdl_diet_lat)

    # regression model - prey base vs diet species richness
    ax_diet_prey = Axis(f_latitude[1, 2], ylabel = "Prey base richness", xlabel = "Diet richness")
    scatter!(df_meta_ppp.numb_prey_spp, df_meta_ppp.RERichness, color = colorgrad[7], alpha=0.5)

    mdl_diet_prey = lm(@formula(RERichness ~ numb_prey_spp), df_meta_ppp)
    new_x = DataFrame(numb_prey_spp = range(minimum(df_meta_ppp.numb_prey_spp), maximum(df_meta_ppp.numb_prey_spp), length=10))
    cf_plot_regression(new_x,ax_diet_prey,mdl_diet_prey)

    # regression model - diet species richness vs latitude
    ax_prey_lat = Axis(f_latitude[2, 1], xlabel = "Latitude", ylabel = "Diet richness")
    scatter!(abs.(df_meta_ppp.Latitude), df_meta_ppp.numb_prey_spp, color = colorgrad[7], alpha=0.5)

    mdl_diet_lat = lm(@formula(numb_prey_spp ~ abs(Latitude)), df_meta_ppp)
    new_x = DataFrame(Latitude = range(0, maximum(abs.(df_meta_ppp.Latitude)), length=10))
    cf_plot_regression(new_x,ax_prey_lat,mdl_diet_lat)

    f_latitude
end
    save("Figure5_latitude.png",f_latitude)


    mdl_diet_lat = lm(@formula(numb_prey_spp ~ abs(Latitude) * northsouth), df_meta_ppp)
    # no indication of a difference between northern and southern hemisphere


# ====================================================================
# Figure 2 - example dynamics
# ====================================================================

using FileIO

img = load("phylopic_tyto.png")


# open up a figure, set up starting versus ending species number
begin
    
f_dynamics = Figure()

    sol_low = all_solutions[42]

    any(isnan, sol_low)

    # low diversity example
    ax1 = Axis(f_dynamics[1,1], ylabel = "Mammals", xlabel = "Years", 
            xticks = ([0, 3650, 2*3650, 3*3650, 4*3650, 5*3650],["0","10","20","30","40","50"]))
    ax2 = Axis(f_dynamics[1,2], ylabel = "Barn Owls", xlabel = "Years", 
            xticks = ([0, 3650, 2*3650, 3*3650, 4*3650, 5*3650],["0","10","20","30","40","50"]))

        for q in 1:3
            lines!(ax1, t_solution, sol_low[q,:], color = colorgrad[7])
        end
        lines!(ax2, t_solution, sol_low[29,:], label="Owls", color=colorgrad[7])

        #= Create an inset axis
        inset = Axis(
            f_dynamics[1, 1],
            width = Relative(0.25),
            height = Relative(0.25),
            halign = :right,
            valign = :top
        )

        image!(inset, img)
        hidedecorations!(inset)
        hidespines!(inset)

        imgplot = image!(ax1, 0.2..0.3, 0.4..0.5, img)
        rotate!(imgplot, π/2)   # 90 degrees
        =#

    sol_high = all_solutions[2]

    # high diversity example
        for q in 1:13
            lines!(ax1, t_solution, sol_high[q,:], color=colorgrad[3])
        end  
        lines!(ax2, t_solution, sol_high[29,:], label="Owls", color=colorgrad[3])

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
        ylims!(ax_avg_eig_real,[-0.8,0.1])
    b3 = scatter!(ax_avg_eig_real, df_meta_ppp.numb_prey_spp, df_meta_ppp.average_eig_ra, color = color_ra, alpha=0.8)
    mdl_eig_spp = lm(@formula(average_eig_ra ~ numb_prey_spp), df_meta_ppp)
    new_x = DataFrame(numb_prey_spp = range(minimum(df_meta_ppp.numb_prey_spp), maximum(df_meta_ppp.numb_prey_spp), length=10))
    cf_plot_regression(new_x,ax_avg_eig_real,mdl_eig_spp)

    # panel 2, shuffled scr's
    ax_avg_eig_sh = Axis(f_stability[1, 2], title = "Shuffled distribution", xlabel = "Prey richness")
        ylims!(ax_avg_eig_sh,[-0.8,0.1])
    b3 = scatter!(ax_avg_eig_sh, df_meta_ppp.numb_prey_spp, df_meta_ppp.average_eig_sh, color = color_sh, alpha=0.8)
    mdl_eig_spp = lm(@formula(average_eig_sh ~ numb_prey_spp), df_meta_ppp)
    cf_plot_regression(new_x,ax_avg_eig_sh,mdl_eig_spp)

    # panel 3, averaged scr's
    ax_avg_eig_avg = Axis(f_stability[1, 3], title = "Averaged", xlabel = "Prey richness")
        ylims!(ax_avg_eig_avg,[-0.8,0.1])
    b3 = scatter!(ax_avg_eig_avg, df_meta_ppp.numb_prey_spp, df_meta_ppp.average_eig_aa, color = color_aa, alpha=0.8)
    mdl_eig_spp = lm(@formula(average_eig_aa ~ numb_prey_spp), df_meta_ppp)
    cf_plot_regression(new_x,ax_avg_eig_avg,mdl_eig_spp)


    # second row, average scr vs stability
    # panel 1, real scr's
    ax_scr_avg = Axis(f_stability[2, 1], xlabel = "Average scr", ylabel = "Average eigenvalue")
        ylims!(ax_scr_avg,[-0.8,0.1])
    scatter!(ax_scr_avg, df_meta_ppp.a_average, df_meta_ppp.average_eig_ra, color = color_ra, alpha=0.8)
    mdl_eig_scr = lm(@formula(average_eig_ra ~ a_average), df_meta_ppp)
    new_x = DataFrame(a_average = range(minimum(df_meta_ppp.a_average), maximum(df_meta_ppp.a_average), length=10))
    cf_plot_regression(new_x,ax_scr_avg,mdl_eig_scr)

    # panel 2, shuffled scr's
    ax_scr_avg_sh = Axis(f_stability[2, 2], xlabel = "Average scr")
        ylims!(ax_scr_avg_sh,[-0.8,0.1])
    scatter!(ax_scr_avg_sh, df_meta_ppp.a_average, df_meta_ppp.average_eig_sh, color = color_sh, alpha=0.8)
    mdl_eig_scr = lm(@formula(average_eig_sh ~ a_average), df_meta_ppp)
    cf_plot_regression(new_x,ax_scr_avg_sh,mdl_eig_scr)

    # panel 3, averaged scr's
    ax_scr_avg_avg = Axis(f_stability[2, 3], xlabel = "Average scr")
        #ylims!(ax_scr_avg_avg,[-0.8,0.1])
    scatter!(ax_scr_avg_avg, df_meta_ppp.a_average, df_meta_ppp.average_eig_aa, color = color_aa, alpha=0.8)
    mdl_eig_scr = lm(@formula(average_eig_aa ~ a_average), df_meta_ppp)
    cf_plot_regression(new_x,ax_scr_avg_avg,mdl_eig_scr)


    # third row, max scr vs stability
    # panel 1, real scr's
    ax_max_eig = Axis(f_stability[3, 1], xlabel = "Max scr")
        ylims!(ax_max_eig,[-0.8,0.1])
    scatter!(ax_max_eig, df_meta_ppp.a_max, df_meta_ppp.average_eig_ra, color = color_ra, alpha=0.8)
    new_x = DataFrame(a_max = range(minimum(df_meta_ppp.a_max), maximum(df_meta_ppp.a_max), length=10))
    mdl_eig_max = lm(@formula(average_eig_ra ~ a_max), df_meta_ppp)
    cf_plot_regression(new_x,ax_max_eig,mdl_eig_max)


    ax_max_eig_sh = Axis(f_stability[3, 2], xlabel = "Max scr")
        ylims!(ax_max_eig_sh,[-0.8,0.1])
    scatter!(ax_max_eig_sh, df_meta_ppp.a_max, df_meta_ppp.average_eig_sh, color = color_sh, alpha=0.8)
    mdl_eig_max = lm(@formula(average_eig_sh ~ a_max), df_meta_ppp)
    cf_plot_regression(new_x,ax_max_eig_sh,mdl_eig_max)

    ax_max_eig_avg = Axis(f_stability[3, 3], xlabel = "Max scr")
        ylims!(ax_max_eig_avg,[-0.8,0.1])
    scatter!(ax_max_eig_avg, df_meta_ppp.a_max, df_meta_ppp.average_eig_aa, color = color_aa, alpha=0.8)
    mdl_eig_max = lm(@formula(average_eig_aa ~ a_max), df_meta_ppp)
    cf_plot_regression(new_x,ax_max_eig_avg,mdl_eig_max)

f_stability

end
save("Figure3_stability.png",f_stability)


# test for a difference in relationship between real and shuffled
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
        scatter!(ax_prey_dens, df_meta_ppp.numb_prey_spp, df_meta_ppp.baow_eq_density_aa, color = color_aa, alpha=0.8)
        scatter!(ax_prey_dens, df_meta_ppp.numb_prey_spp, df_meta_ppp.baow_eq_density_sh, color = color_sh, alpha=0.8)
        scatter!(ax_prey_dens, df_meta_ppp.numb_prey_spp, df_meta_ppp.baow_eq_density_ra, color = color_ra, alpha=0.8)
        text!(ax_prey_dens,0, 12, text = "A")
        fit = curve_fit(model, df_meta_ppp.numb_prey_spp, df_meta_ppp.baow_eq_density_ra, p0; lower = lower_p, upper = upper_p)
        y_fit = model(xrange, fit.param)
        lines!(ax_prey_dens, xrange, y_fit, color=color_ra, label="", linewidth=2)

        fit = curve_fit(model, df_meta_ppp.numb_prey_spp, df_meta_ppp.baow_eq_density_sh, p0; lower = lower_p, upper = upper_p)
        y_fit = model(xrange, fit.param)
        lines!(ax_prey_dens, xrange, y_fit, color=color_sh, label="", linewidth=2)

        fit = curve_fit(model, df_meta_ppp.numb_prey_spp, df_meta_ppp.baow_eq_density_aa, p0; lower = lower_p, upper = upper_p)
        y_fit = model(xrange, fit.param)
        lines!(ax_prey_dens, xrange, y_fit, color=color_aa, label="", linewidth=2)

    # second panel, average scrs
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
    axislegend(ax_max_dens, [b3, b2, b1], ["Real", "Shuffled", "Averaged"], position = :rt)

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


density_model1 = lm(@formula(average_eig_ra ~ z_numb_prey_spp + z_a_average), df_meta_ppp)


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

    using HypothesisTests
    EqualVarianceTTest(df_meta_ppp.average_eig_ra, df_meta_ppp.average_eig_sh)
    EqualVarianceTTest(df_meta_ppp.average_eig_ra, df_meta_ppp.average_eig_aa)


#=EqualVarianceTTest
, strokewidth = 1,strokecolor = :white
=#

    density_model1 = lm(@formula(average_eig_sh ~ numb_prey_spp * a_average * empirical_skew), df_meta_ppp)
    density_model1 = lm(@formula(average_eig_ra ~ numb_prey_spp * a_average * empirical_skew), df_meta_ppp)
    density_model1 = lm(@formula(average_eig_aa ~ numb_prey_spp * a_average * empirical_skew), df_meta_ppp)

    density_model1 = lm(@formula(average_eig_ra ~ numb_prey_spp * empirical_skew), df_meta_ppp)
    density_model1 = lm(@formula(average_eig_ra ~ numb_prey_spp * a_average), df_meta_ppp)

    
# ====================================================================

# ====================================================================
# Figure 5 - latitude
# ====================================================================

color_lb = "#c28753"
color_db = "#513d3c"
f_latitude = Figure()
    ax_lat_stability = Axis(f_latitude[1, 1], xlabel = "abs Latitude", ylabel = "Average eigenvalue")
        ylims!(ax_lat_stability,[-0.8,0.1])
    scatter!(ax_lat_stability, abs.(df_meta_ppp.Latitude), df_meta_ppp.average_eig_ra, color = color_lb, alpha=0.9)
    scatter!(ax_lat_stability, abs.(df_meta_ppp.Latitude), df_meta_ppp.average_eig_aa, color = color_db, alpha=0.9)

    ax_lat_diversity = Axis(f_latitude[1, 2], xlabel = "abs Latitude", ylabel = "Prey species richness")
        #ylims!(ax_lat_diversity,[-0.8,0.1])
    scatter!(ax_lat_diversity, abs.(df_meta_ppp.Latitude), df_meta_ppp.numb_prey_spp, color = colorgrad[2], alpha=0.5)

    ax_lat_skew = Axis(f_latitude[1, 3], xlabel = "abs Latitude", ylabel = "Empirical skew")
        #ylims!(ax_lat_diversity,[-0.8,0.1])
    scatter!(ax_lat_skew, abs.(df_meta_ppp.Latitude), df_meta_ppp.empirical_skew, color = colorgrad[2], alpha=0.5)



    density_model1 = lm(@formula(average_eig_ra ~ abs(Latitude)), df_meta_ppp)
    density_model1 = lm(@formula(numb_prey_spp ~ abs(Latitude)), df_meta_ppp)
    density_model1 = lm(@formula(empirical_skew ~ abs(Latitude)), df_meta_ppp)

    
    density_model1 = lm(@formula(average_eig_ra ~ Latitude * numb_prey_spp), df_meta_ppp)


    save("Figure5_latitude.png",f_latitude)

findall(df_meta_ppp.average_eig_ra .== maximum(df_meta_ppp.average_eig_ra))
sol_retcode[344]

# ====================================================================
# Figure 4 - assess what prey body sizes tend to have higher interaction strengths
# ====================================================================

# go through the data sets and pull out the max a and the corresponding body mass
mass_max = zeros(Float64, howmanystudies)
a_max = zeros(Float64, howmanystudies)

for i = 1:355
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
    hist!(ax_hist1, log10.(df_slopes.mass_max), offset = -1.5, normalization = :pdf, color = colorgrad[3], strokewidth = 1, strokecolor = :white)

    save("Figure4_mass.png",f_mass)

# ====================================================================
# add up mammal productivity
# ====================================================================


    density_model1 = lm(@formula(baow_eq_density_ra ~ sum_r_max), df_meta_ppp)

f_productivity = Figure()
    ax_prod = Axis(f_productivity[1, 1], xlabel = "Total productivity", ylabel = "Barn owl abundance")
        ylims!(ax_lat_stability,[-0.8,0.1])
    scatter!(ax_prod, df_meta_ppp.numb_prey_spp, df_meta_ppp.baow_eq_density_ra, color = color_ra, alpha=0.9)
sum_r_max

    ########


    # 


    
    #######


#=    
    # make and plot a least-squares line for the count-density rank relationship
    lsline = lm(@formula(prey_a ~ PreyMass), df_diet) # regression
    new_x_for_lsline = DataFrame(PreyMass = 1:1:maximum(df_diet.PreyMass)) # make new x
    df_predict_y = predict(lsline,new_x_for_lsline) # make new y
    lines!(ax_mass,new_x_for_lsline.PreyMass,df_predict_y) # plot line

    mass_pval[i] = coeftable(lsline).cols[4][2]
    mass_slopes[i] = coeftable(lsline).cols[1][2]

f_mass = Figure()
    ax_mass = Axis(f_mass[1, 1], xlabel = "Body mass", ylabel = "Space clearance rate")

    mass_pval = zeros(Float64, howmanystudies)
    mass_slopes = zeros(Float64, howmanystudies)


    df_slopes = DataFrame(pval = mass_pval)
    df_slopes[!, :mass_slopes] = mass_slopes
    df_slopes[!, :mass_max] = mass_max
    df_slopes[!, :a_max] = a_max

    df_slopes = df_slopes[findall(df_slopes.pval .< 0.05),:] # drop rows with 0 body mass

    sum(df_slopes.mass_slopes .> 0.0)
    findall(df_slopes.mass_slopes .< 0.0)

    ax_hist = Axis(f_mass[1, 2], xlabel = "Slope", ylabel = "Frequency")
    hist!(ax_hist, df_slopes.mass_slopes)

        hist!(ax_hist, df_slopes.mass_slopes)

    scatter!(ax_mass, df_diet.PreyMass, df_diet.prey_a, color = :blue, alpha=0.8)

    scatter!(ax_hist, df_slopes.mass_max, df_slopes.a_max, color = :blue, alpha=0.8)
        hist!(ax_hist, log.(df_slopes.mass_max))
=#

# ====================================================================
# make the stability figures
# ====================================================================





    ax_loss = Axis(f_stability[1, 3], xlabel = "Ending richness", ylabel = "Maximum eigenvalue")
    scatter!(ax_loss, df_meta_ppp.num_extant_prey, df_meta_ppp.stability_measure, color = :black, alpha=0.8)


        df_meta_drop = df_meta_ppp[findall(df_meta_ppp.kurt_a .!= 0),:] # drop rows with 0 body mass

f_skew = Figure()

    ax_empirical_skew_spp = Axis(f_skew[2, 1], xlabel = "Number of prey speces", ylabel = "Empirical skewness")
    scatter!(ax_empirical_skew_spp, df_meta_drop.numb_prey_spp, df_meta_drop.empirical_skew, color = :black, alpha=0.5)

    ax_empirical_skew_a = Axis(f_skew[2, 2], xlabel = "Average scr (a)", ylabel = "Empirical skewness")
    scatter!(ax_empirical_skew_a, df_meta_drop.a_average, df_meta_drop.empirical_skew, color = :black, alpha=0.5)


    save("BarnOwlSkew.png",f_skew)



    ax_eq = Axis(f_stability[1, 4], xlabel = "BAOW eq density", ylabel = "Maximum eigenvalue")
    scatter!(ax_eq, df_meta_ppp.baow_eq_density, df_meta_ppp.stability_measure, color = :black, alpha=0.8)

    ax_prey_loss = Axis(f_stability[2, 3], xlabel = "Starting richness", ylabel = "Average scr (a)")
    scatter!(ax_prey_loss, df_meta_ppp.numb_prey_spp, df_meta_ppp.num_extant_prey, color = :black, alpha=0.8)
    lines!(ax_prey_loss, [0,10], [0,10], color = :blue)


    save("BarnOwlStability.png",f_stability)




    density_model1 = lm(@formula(stability_measure ~ baow_a * numb_prey_spp), df_meta_ppp)
    density_model1 = lm(@formula(baow_a ~ numb_prey_spp), df_meta_ppp)


    density_model1 = lm(@formula(baow_eq_density ~ baow_a * numb_prey_spp), df_meta_ppp)

    density_model1 = lm(@formula(average_eig ~ a_average * numb_prey_spp), df_meta_ppp)

findall(df_meta_ppp.baow_eq_density .== 0.0)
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
# save the data set as a csv
CSV.write("BarnOwlProcessed_20.csv", df_meta2)

# reload it if you are just doing StatsBase
df_meta2 = CSV.read("BarnOwlProcessed_20.csv",DataFrame) # read in density data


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

# ====================================================================
# ====================================================================


# trying to get a prey productivity measurement





# ====================================================================
# ====================================================================





# save the candidate h and proportion data from the iterative run
dataout = DataFrame(cand_h = candidate_h,
    prop_meeting_rule = prop_prey_meeting_rule)
varied_h_results = CSV.write("Vary_h_results.csv", dataout)

# if you want to read back in the varied h results
varied_h_results = CSV.read("Vary_h_results.csv",DataFrame) # read in density data
# ====================================================================

# ===============================================================
# estimate the lower bound of the handling time
# ===============================================================
h_lower_bound = 1/mean(skipmissing(df_meta.PreyPerPellet))/3

# ===============================================================
# coming back to the net energy gain figure - main OFT figure
# ===============================================================
f_net_energy
    text!(ax_net,(770,11.8), text = "A")
    prop_prey_meeting_rule = num_NE_diffs_over_zero / num_NE_diffs_tested
save("Net_energy_return_of_prey_log.png",f_net_energy)
using CairoMakie
save("Net_energy_return_of_prey_log.pdf",f_net_energy)

# ===================================================

# ====================================================================
# Plot h against the proportion of diet matching the rule - Figure 2
# only works if you have run the whole vector of candidate h's
# ====================================================================

#f_h_by_OF = Figure()
    ax_h = Axis(f_net_energy[1, 2], xlabel = "Handling time (days)", ylabel = "Proportion meeting rule")
    xlims!(ax_h,[0,0.2])
    scatter!(ax_h,varied_h_results.cand_h, varied_h_results.prop_meeting_rule, color = :black)
    lines!(ax_h,varied_h_results.cand_h, varied_h_results.prop_meeting_rule, color = :black, alpha=0.4)
    lines!(ax_h,[0.02,0.02],[0,1], color = colorgrad[8], linewidth = 4)
        text!(ax_h,(0.02+0.001,0.25), text = "Estimated handling time")
        text!(ax_h,(0.185,0.98), text = "B")
    save("VariationInH.png",f_h_by_OF)

# ====================================================================
# Plot the body mass distribution of prey at the species level
# ====================================================================
df_mass_by_species = combine(groupby(df_baow, :PreyScientificName), :PreyMass .=> mean)

f_miss_dist = Figure()
    ax_mass_dist = Axis(f_miss_dist[1, 1], xlabel = "Body mass (g)", ylabel = "Frequency")
    hist!(log10.(df_mass_by_species.PreyMass_mean), color = :white, strokewidth = 1, strokecolor = colorgrad[8])
# ====================================================================

# ===================================================================
# coming back to the rank difference against prey body mass figure # not using this figure
# ===================================================================
# plot a horizontal line at 0
lines!(ax_mass_rank,2:4e3,0:0,color = :black, linewidth=2)
    save("Body_size_relative_freqs.png",f_mass_rank)
# ===================================================

# ===============================================================
# coming back to the density and mass rank correlations figure
# ===============================================================

f_ranks
    # some regressions don't have enough points to work
    df_tests = dropmissing(df_meta2,:dens_slopes)

    length(df_tests.dens_slopes[findall(df_tests.dens_slopes .> 0.0)]) / size(df_tests,1)

    # draw a 1:1 line overtop
    lines!(ax_dens,1:20,1:20,color = :black, linewidth=2)
        text!(ax_dens,(20,19), text = "1:1")

    hist!(ax_hist_dens,df_tests.dens_slopes, color = colorgrad[8], strokewidth = 1, strokecolor = :white)
        lines!(ax_hist_dens,0:0,0:100,color = :black, linewidth=2, linestyle = :dash)
        text!(ax_hist_dens,(-1,100), text = "B")
        
        text!(ax_dens,(2,19.5), text = "A")

        #using CairoMakie

        save("Density_count_correlations.pdf",f_ranks)

# ===================================================
# see if species diversity influences diet diversity
# ===================================================

df_meta2[!, :l_re] = log10.(df_meta2.RERichness) # add logged variable to dataframe
df_meta2[!, :l_ns] = log10.(df_meta2.numb_prey_spp) # add logged variable to dataframe

# there are some zeros, so drop these out
df_meta_subset = df_meta2

# run the model
model_richness = fit(MixedModel, @formula(l_ns ~ l_re + (1|ecozone)), df_meta_subset)

# get predictions
xgrid = range(minimum(df_meta_subset.l_re), maximum(df_meta_subset.l_re), length=10) # new range of x's
new_df = DataFrame(l_ns = 0.0,l_re = xgrid,ecozone = first(df_meta_subset.ecozone)) # construct dataframe of predictors

# do the prediction
yhat = predict(model_richness, new_df; new_re_levels=:population)

# have to manually get the confidence band on the regression
V = vcov(model_richness)
X = modelmatrix(model_richness.formula, new_df)
se = sqrt.(sum((X[1] * V) .* X[1], dims=2))

lower = yhat .- 1.96 .* se
upper = yhat .+ 1.96 .* se

# plot local diversity against diet diversity with a linear regression
diversity_test = Figure()
    ax_div = Axis(diversity_test[1, 1], xlabel = "log10 Richness of rodents and true insectivores", ylabel = "log10 Species richness in diet")
    a1 = scatter!(ax_div, df_meta_subset.l_re, df_meta_subset.l_ns, color = colorgrad[8], alpha=0.4)

    band!(ax_div,new_x.l_re,lower[:],upper[:], color = (:gray, 0.2))
    rod = lines!(ax_div,new_x.l_re, yhat, linewidth = 2, color = :black)

    save("Prey_richness.png",diversity_test)

# ===================================================
# try to explain variation in density slopes
# ===================================================

# first just checking if different major areas around the world differ
model_ecozone = lm(@formula(dens_slopes ~ ecozone), df_meta_subset)
# some diffs by ecozone, so we'll use ecozone as a random effect

# start with all terms, backwards select
model_1 = fit(MixedModel, @formula(dens_slopes ~ numb_prey_spp + RERichness + RaptorRichness + FreqBirds + (1|ecozone)), df_meta_subset)
# just confirm that freq birds doesn't have an effect on its own
model_FreqBirds = fit(MixedModel, @formula(dens_slopes ~ FreqBirds + (1|ecozone)), df_meta_subset)

# do the model without freq_birds
model_2 = fit(MixedModel, @formula(dens_slopes ~ numb_prey_spp + RERichness + RaptorRichness + (1|ecozone)), df_meta_subset)
# all terms significant

# check for significant interactions - nothing to see here
model_3 = fit(MixedModel, @formula(dens_slopes ~ numb_prey_spp * RERichness * RaptorRichness + (1|ecozone)), df_meta_subset)

# test NE intake separately because this reduces the sample size to 330
model_NE_intake = fit(MixedModel, @formula(dens_slopes ~ NE_intake + (1|ecozone)), df_meta_subset)

    #rare_richness = Int(round(df_meta_ppp.DietRichness_rare[i], digits = 0))
    #if rare_richness > size(df_diet,1)
    #    rare_richness = size(df_diet,1)
    #end

    #df_diet = df_diet[sample(1:nrow(df_diet), rare_richness, replace=false), :]
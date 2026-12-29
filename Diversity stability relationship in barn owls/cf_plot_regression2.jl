function cf_plot_regression2(new_x,plotaxis,mdl,dist,plotline)

    # Assumes simple linear regression with intercept
    X = hcat(ones(nrow(new_x)), new_x[:, 1])

    # Predictions
    yhat = X * coef(mdl)

    # Covariance matrix of regression coefficients
    V = vcov(mdl)

    # Standard errors of predicted means
    se = sqrt.(vec(sum((X * V) .* X, dims=2)))

    # 95% confidence intervals
    critical = quantile(TDist(dof_residual(mdl)), 0.975)
    critical = quantile(Normal(), 0.975)

    lower = yhat .- critical .* se
    upper = yhat .+ critical .* se

    # this reflects a choice to include the main regression line, which you can omit if not significant
    if plotline == 1
        if dist == "gamma"
            rod = lines!(plotaxis,new_x[:,1], exp.(yhat), linewidth = 2, color = :black)
        elseif dist == "normal"
            rod = lines!(plotaxis,new_x[:,1], yhat, linewidth = 2, color = :black)
        end
    end

    if dist == "gamma"
        band!(plotaxis,new_x[:,1],exp.(lower),exp.(upper), color = (:gray, 0.2))
    elseif dist == "normal"
        band!(plotaxis,new_x[:,1],lower,upper, color = (:gray, 0.2))
    end

end
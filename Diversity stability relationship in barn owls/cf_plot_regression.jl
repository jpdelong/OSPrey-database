function cf_plot_regression(new_x,plotaxis,mdl)

    df_predict_y = predict(mdl, new_x, interval=:confidence, level=0.95)

    df_predict_y[!, :prediction] = convert.(Float64, df_predict_y.prediction)
    df_predict_y[!, :lower] = convert.(Float64, df_predict_y.lower)
    df_predict_y[!, :upper] = convert.(Float64, df_predict_y.upper)

    band!(plotaxis,new_x[:,1],df_predict_y.lower,df_predict_y.upper, color = (:gray, 0.2))
    rod = lines!(plotaxis,new_x[:,1], df_predict_y.prediction, linewidth = 2, color = :black)

end
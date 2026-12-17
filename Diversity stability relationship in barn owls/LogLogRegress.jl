# this is a function to conduct a log log OLS regression
# and return the predicted fit and cis
# along with the model output

function LogLogRegress(df_to_fit,xname,yname)
   
    xname = Symbol(xname)
    yname = Symbol(yname)

    new_df = select(df_to_fit,[xname,yname])

    rename!(new_df, xname => :x)
    rename!(new_df, yname => :y)

    fitted_model = lm(@formula(log(y) ~ log(x)),new_df)    

    new_x = DataFrame(x = range(minimum(skipmissing(new_df.x)), maximum(skipmissing(new_df.x)), length=10))

    df_predict_y = predict(fitted_model, new_x, interval=:confidence, level = 0.95)
    #df_predict_y[!,:x] = new_x
    df_predict_y[!,:prediction] = convert.(Float64,df_predict_y.prediction)
    df_predict_y[!,:lower] = convert.(Float64,df_predict_y.lower)
    df_predict_y[!,:upper] = convert.(Float64,df_predict_y.upper)
    
    return [fitted_model df_predict_y new_x]
end
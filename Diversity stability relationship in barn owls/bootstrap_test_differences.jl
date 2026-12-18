function bootstrap_test_differences(x1,y1,y2,B,p0,lower_p,upper_p)

@. model(x, p) = p[1]*x / (1 + p[1]*p[2]*x)

n1 = length(y1) # length of data vector to set bootstrap size
n2 = length(y2)

npar = length(p0)

boot1 = Matrix{Float64}(undef, B, npar) # empty matrices for storage
boot2 = Matrix{Float64}(undef, B, npar)

for b in 1:B

    # Independently resample each dataset
    idx1 = sample(1:n1, n1, replace=true)
    idx2 = sample(1:n2, n2, replace=true)

    # Refit the model
    f1 = curve_fit(model, x1[idx1], y1[idx1], p0; lower = lower_p, upper = upper_p)
    f2 = curve_fit(model, x1[idx2], y2[idx2], p0; lower = lower_p, upper = upper_p)

    # Store parameter estimates
    boot1[b, :] = coef(f1)
    boot2[b, :] = coef(f2)

end

boot_compare_ra_aa1 = boot1[:,1] .- boot2[:,1]'
boot_compare_ra_aa2 = boot1[:,2] .- boot2[:,2]'

return boot_compare_ra_aa1, boot_compare_ra_aa2



end
import numpy as np 
import arviz as az
import corner
import matplotlib.pyplot as plt 
import exoplanet as xo 
import lightkurve as lk 
import astropy.units as units
from astropy.time import Time 
from astropy.timeseries import BoxLeastSquares
from scipy.stats import norm 
from statsmodels.graphics.tsaplots import plot_acf
import theano 
import aesara_theano_fallback.tensor as tt


# as docstring to all of these 

def diagnostic_plots(lc, lc_final, transits, transit_windows, param_lists, model, difference, std_calculated, mean_tweaked, sigma, flags_nsigma):
    
    # Model/data comparison plot
    p = lc.scatter()
    plt.close()
    fig, ax = plt.subplots(figsize=(12,6))
    plt.plot(lc.time.value,lc.flux.value,color='k',marker='o',ls='',label='data')
    plt.plot(lc.time.value,difference,marker='o',ls='',color='green',label='difference')
    plt.plot(lc.time.value, model+1,color='orange',lw=3,label='model')
    plt.xlabel(p.get_xlabel())
    plt.ylabel(p.get_ylabel())
    plt.xlim(min(lc.time.value), min(lc.time.value)+100)
    plt.ylim(mean_tweaked-(10*std_calculated), mean_tweaked+(10*std_calculated))
    plt.legend(loc='lower left',fontsize=12)
    plt.show()
    
    # Cumulative distribution function plot
    fig, ax = plt.subplots()
    diff_sorted = np.sort(1-difference)
    norm_cdf = norm.cdf((diff_sorted - (1 - mean_tweaked))/std_calculated)
    N = len(diff_sorted)
    p = np.arange(N)
    plt.plot(p, diff_sorted,label='residuals',color='deeppink',zorder=1)
    plt.plot(norm_cdf*N, diff_sorted, label='gaussian',color='k',zorder=0)
    plt.ylim(1-mean_tweaked-5*std_calculated, 1-mean_tweaked+5*std_calculated)
    #plt.axhline(1-mean_tweaked,color='k')
    plt.axhline(1-mean_tweaked-std_calculated,color='k',ls='dashed')
    plt.axhline(1-mean_tweaked+std_calculated,color='k',ls='dashed')
    plt.xlabel("Frequency")
    plt.ylabel("Flux")
    plt.legend(fontsize=12)
    #plt.savefig('output/Kepler-62/long/Kepler-62_plots/diagnostic_plots/K62-cdf.jpg', dpi=300, bbox_inches="tight")
    
    # Residuals histogram plot
    fig, ax = plt.subplots()
    if np.log10(len(lc.time)) >= 6: 
        bins_number = 20000
    elif 5 < np.log10(len(lc.time)) < 6: 
        bins_number = 10000
    else:
        bins_number = 1000
    h, bins = np.histogram(1-difference, bins=bins_number)
    plt.hist(1-difference, bins=bins, density=True,color='cornflowerblue')
    plt.plot(bins, norm(1-mean_tweaked, std_calculated).pdf(bins), linewidth=2, color='black',label='gaussian')
    plt.axvline(1-mean_tweaked-(sigma*std_calculated),ls='dashed',color='k')
    plt.axvline(1-mean_tweaked+(sigma*std_calculated),ls='dashed',color='k',label="{0}-sigma".format(sigma))
    plt.ylim(1e-6,1e4)
    plt.xlim(1-mean_tweaked-(10*std_calculated), 1-mean_tweaked+(10*std_calculated))
    plt.yscale('log')
    plt.xlabel("Residuals")
    plt.ylabel("Probability")
    plt.legend(fontsize=12,loc='upper right')
    #plt.savefig('output/Kepler-62/long/Kepler-62_plots/diagnostic_plots/K62-histogram.jpg', dpi=300, bbox_inches="tight")
    
    # Highlighting outliers plot
    fig, ax = plt.subplots(figsize=(10,4))
    plt.scatter(lc.time.value, lc.flux.value,color='k',label='data',s=0.5,alpha=0.5)
    plt.plot(lc.time.value, model+1,color='deeppink',label='model')
    plt.scatter(lc.time.value[flags_nsigma], lc.flux.value[flags_nsigma],label='{0}-sigma outliers'.format(sigma),color='blue')
    plt.ylim(mean_tweaked-(10*std_calculated), mean_tweaked+(10*std_calculated))
    plt.xlim(min(lc.time.value), min(lc.time.value)+200)
    plt.xlabel("Time [BKJD]")
    plt.ylabel("Normalized flux")
    plt.legend(fontsize=10,loc='lower right')
    #plt.savefig('K62-outliers.jpg', dpi=300, bbox_inches="tight")
    
    # Outlier distribution plot
    fig, ax = plt.subplots()
    plt.scatter(difference[flags_nsigma],model[flags_nsigma],label='outliers',color='k')
    plt.xlabel("difference")
    plt.ylabel("model")
    plt.legend(fontsize=12)
    plt.show()
    
    # Phase folded light curves plot
    fig, ax = plt.subplots(len(param_lists['pl_letter']), figsize=(12,20))
    with plt.style.context(lk.MPLSTYLE):
        for i, letter in enumerate(param_lists['pl_letter']):
            if lc.time.format == 'bkjd':
                epoch_time = Time(param_lists["pl_tranmid"][i],format="jd").bkjd
            elif lc.time.format == 'btjd':
                epoch_time = Time(param_lists["pl_tranmid"][i],format="jd").btjd
            else: 
                epoch_time = None
                print('error. could not identify time system used for light curve (e.g., BKJD or BTJD)')
            ax[i] = lc_final.fold(period=param_lists["pl_orbper"][i],
                               epoch_time=epoch_time).scatter(ax=ax[i], label=param_lists["pl_name"][i], alpha=0.04, color='k')
            ax[i].get_legend().remove()
            ax[i].set_xlabel('Time since transit (days)')
            ax[i].set_title('Planet '+ str(letter),fontsize=20)
        plt.tight_layout()
        #plt.savefig('output/Kepler-62/long/Kepler-62_plots/diagnostic_plots/K62-folded.jpg', dpi=300, bbox_inches="tight")
    
    # Transit windows plot 
    plt.figure(figsize=(10,4))
    plt.scatter(lc_final.time.value, lc_final.flux.value, label='data')
    plt.scatter(transit_windows.time.value, transit_windows.flux.value, label='transit windows')
    plt.scatter(transits.time.value, transits.flux.value, label='transits')
    plt.plot(lc.time.value, model+1, label='model', color='k')
    plt.xlim(min(lc_final.time.value), min(lc_final.time.value)+20)
    plt.legend(fontsize=10,loc='lower left')
    plt.show()
            
        
def periodogram_lomb_scargle(lc_final):
    x = lc_final['time'].value 
    y = lc_final['flux'].value 

    results = xo.estimators.lomb_scargle_estimator(x, y, max_peaks=5, min_period=0.1, max_period=100.0, samples_per_peak=50)

    peak = results["peaks"][0]
    freq, power = results["periodogram"]
    plt.plot(1 / freq, power, "k")
    plt.axvline(peak["period"], color="k", lw=4, alpha=0.3)
    plt.xlim((1 / freq).min(), (1 / freq).max())
    plt.yticks([])
    plt.xlabel("period [days]")
    _ = plt.ylabel("power")
    plt.show()
    return peak
    

def periodogram_boxleastsquares(lc_final, lower_period, upper_period):

    x = lc_final['time'].value 
    y = lc_final['flux'].value 

    m = np.zeros(len(x), dtype=bool)
    period_grid = np.exp(np.linspace(np.log(lower_period), np.log(upper_period), 5000))
    bls_results = []
    periods = []
    t0s = []
    depths = []
    
    # Compute the periodogram for each planet by iteratively masking out
    # transits from the higher signal to noise planets. Here we're assuming
    # that we know that there are exactly two planets.
    for i in range(10):
        bls = BoxLeastSquares(x[~m], y[~m])
        bls_power = bls.power(period_grid, 0.1, oversample=20)
        bls_results.append(bls_power)

        # Save the highest peak as the planet candidate
        index = np.argmax(bls_power.power)
        periods.append(bls_power.period[index])
        t0s.append(bls_power.transit_time[index])
        depths.append(bls_power.depth[index])

        # Mask the data points that are in transit for this candidate
        m |= bls.transit_mask(x, periods[-1], 0.5, t0s[-1])
        
    fig, axes = plt.subplots(len(bls_results), 2, figsize=(15, 20))

    for i in range(len(bls_results)):
         # Plot the periodogram
        ax = axes[i, 0]
        ax.axvline(np.log10(periods[i]), color="C1", lw=5, alpha=0.8)
        ax.plot(np.log10(bls_results[i].period), bls_results[i].power, "k")
        ax.annotate("period = {0:.4f} d".format(periods[i]),
            (0, 1),xycoords="axes fraction",xytext=(5, -5),textcoords="offset points",
            va="top",
            ha="left",
            fontsize=12)
        ax.set_ylabel("bls power")
        ax.set_yticks([])
        ax.set_xlim(np.log10(period_grid.min()), np.log10(period_grid.max()))
        if i < len(bls_results) - 1:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("log10(period)")

        # Plot the folded transit
        ax = axes[i, 1]
        p = periods[i]
        x_fold = (x - t0s[i] + 0.5 * p) % p - 0.5 * p
        m = np.abs(x_fold) < 0.5
        ax.plot(x_fold[m], y[m], ".k")

        # Overplot the phase binned light curve
        bins = np.linspace(-0.51, 0.51, 100)
        denom, _ = np.histogram(x_fold, bins)
        num, _ = np.histogram(x_fold, bins, weights=y)
        denom[num == 0] = 1.0
        #ax.scatter(0.5 * (bins[1:] + bins[:-1]), num / denom, color="C1")

        ax.set_xlim(-0.5, 0.5)
        ax.set_ylabel("relative flux [ppt]")
        if i < len(bls_results) - 1:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("time since transit")

    _ = fig.subplots_adjust(hspace=0.02)
    plt.tight_layout()
    plt.show() 


def plot_fittedlightcurves(transit_windows, param_lists, map_soln):
    system_name = param_lists['pl_name'][0][0:-2]
    
    t = transit_windows["time"].value
    y = transit_windows["flux"].value
    gp_mod = map_soln["gp_pred"] + map_soln["mean"]

    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    
    # plotting gp_model against data 
    ax = axes[0]
    ax.scatter(transit_windows["time"].value, transit_windows["flux"].value, color="k", label="data (transits removed)", s=2)
    ax.plot(t, gp_mod, color="green", label="GP model",lw=2.5)
    ax.legend(fontsize=8, loc=3, bbox_to_anchor=(1, 0.4))
    ax.set_ylabel("normalized flux")
    ax.yaxis.set_label_coords(-0.15, 0.5)

    # plotting de-trended data 
    ax = axes[1]
    ax.scatter(t, y - gp_mod, color="k", label="de-trended data", s=2)
    for i, l in enumerate(param_lists['pl_letter']):
        ax.plot(t, map_soln["light_curves"][:, i], label="planet {0}".format(l), lw=2)
    ax.legend(fontsize=8, loc=3, bbox_to_anchor=(1, 0.2))
    ax.set_ylabel("de-trended flux")
    
    # plotting residuals 
    ax = axes[2]
    mod = gp_mod + np.sum(map_soln["light_curves"], axis=-1)
    rms = np.sqrt(np.median((y-mod)**2))
    mask = np.abs(y-mod) < 7 * rms
    ax.scatter(t, y - mod, color="k", label='residuals', s=2, zorder=2)
    plt.plot(t[~mask], (y-mod)[~mask], "xr", label="outliers",zorder=1)
    ax.axhline(0, color="#aaaaaa", lw=1)
    ax.legend(fontsize=8, loc=3, bbox_to_anchor=(1, 0.4))
    ax.set_ylabel("residuals")
    
    plt.xlim(min(t), min(t)+200)
    plt.xlabel("time [BKJD]")
    plt.tight_layout()
    #plt.savefig('output/'+system_name+'/long/'+system_name+'_plots/model_plots/detrended_fitted.png', dpi=300, bbox_inches="tight")

    return fig, mask 


def folded_plots(lc_final, param_lists, map_soln):
    system_name = param_lists['pl_name'][0][0:-2]
    
    detrended_data = lk.LightCurve(time=lc_final['time'], flux=lc_final['flux']-map_soln["gp_pred"])
    gp_model = lk.LightCurve(time=lc_final['time'], flux=map_soln['gp_pred']+map_soln['mean'])
    
    fig, ax = plt.subplots(len(param_lists['pl_letter']), figsize=(12,20))
    with plt.style.context(lk.MPLSTYLE):
        for n, letter in enumerate(param_lists['pl_letter']):

            model = lk.LightCurve(time=lc_final['time'], flux=map_soln["light_curves"][:,n]+map_soln['mean'])
            #lc_final.fold(period=map_soln['period'][n], epoch_time=map_soln['t0'][n]).scatter(ax=ax[n], alpha=1, label='data',color='steelblue',s=20)
            detrended_data.fold(period=map_soln['period'][n], epoch_time=map_soln['t0'][n]).scatter(ax=ax[n], label='stellar variability removed', color='palevioletred',s=20)
            model.fold(period=map_soln['period'][n], epoch_time=map_soln['t0'][n]).plot(ax=ax[n],color='k',lw=2,label='model')
            ax[n].set_xlim(-0.5,0.5)
            ax[n].legend(loc='lower right',fontsize=12)
            ax[n].set_title('Planet '+ str(letter),fontsize=20)
            ax[n].set_xlabel('Time since transit (days)')
            ax[n].set_ylabel('Normalized flux')
        plt.tight_layout()  
        #plt.savefig('output/'+system_name+'/long/'+system_name+'_plots/model_plots/detrended_folded.png', dpi=300, bbox_inches="tight")
        
    
    
def plot_psd(map_soln):
    fig, ax = plt.subplots()
    plt.title("initial psd")
    #plt.text(.02, .01, 'Q={0}'.format(
    #    np.round(np.exp(map_soln['log_Q']),decimals=2)), ha='left', va='bottom', transform=ax.transAxes)
    freq = np.linspace(0.01,10,5000)
    plt.loglog(freq, map_soln['psd'], ":k", label="full model")
    plt.xlim(freq.min(), freq.max())
    plt.xlabel("frequency [1 / day]")
    plt.ylabel("power [day flux$^2$]")
    plt.show()


def acf_plot(notransits, gp_map_soln, offset):
    lags = 500
    cadence_offset = np.linspace(0, lags-1, lags)
    tau = cadence_offset*offset

    # SHO term 1 (Q > 1/2)
    jitter = np.exp(gp_map_soln['log_jitter'])
    sigma_1 = np.exp(gp_map_soln['log_sigma_1'])
    rho = np.exp(gp_map_soln['log_rho_1'])
    Q = np.exp(gp_map_soln['log_Q_1'])
    w0 = 2*np.pi / rho
    eta = np.sqrt(np.abs(1 - (1/(4*Q**2))))
    shape_1 = np.exp(-w0 * tau / (2*Q)) * (np.cos(eta * w0 * tau) + 1/(2*eta*Q)*np.sin(eta * w0 * tau))

    # SHO term 2 (Q < 1/2)
    sigma_2 = np.exp(gp_map_soln['log_sigma_2'])
    rho = np.exp(gp_map_soln['log_rho_2'])
    Q = np.exp(gp_map_soln['log_Q_2'])
    w0 = 2*np.pi / rho
    # Written as two decaying exponentials so that nothing overflows
    f = np.sqrt(1 - 4*Q**2)
    a = w0 * tau / (2*Q)
    shape_2 = 0.5 * ((1 + 1/f) * np.exp(-a * (1 - f))
                     + (1 - 1/f) * np.exp(-a * (1 + f)))

    # Normalize by the total variance so the autocorrelation is 1 at zero lag
    jitter_var = jitter**2 + np.mean(notransits['flux_err']**2)
    total_var = sigma_1**2 + sigma_2**2 + jitter_var
    kernel = (sigma_1**2 * shape_1 + sigma_2**2 * shape_2) / total_var
    kernel[0] = 1.0  # white noise contributes only at zero lag

    fig, ax = plt.subplots()
    #acf_quarter = acf(lc_i['flux'] - np.mean(lc_i['flux']), nlags=499, missing='conservative')
    #ax.scatter(cadence_offset, acf_quarter - np.mean(acf_quarter[10:20]))
    plot_acf(notransits['flux'] - np.mean(notransits['flux']), lags=lags, use_vlines=False, ax=ax, missing='conservative')
    ax.scatter(cadence_offset, kernel, color='black')
    #ax.set_xlim(0,50)
    #ax.set_ylim(0.1,1)

def acf_plot_old(notransits, gp_map_soln, offset=0.0204166667):
    lags = 500

    # SHO term 1 (Q > 1/2)

    jitter = np.exp(gp_map_soln['log_jitter'])
    sigma = np.exp(gp_map_soln['log_sigma_1'])
    rho = np.exp(gp_map_soln['log_rho_1']) 
    Q = np.exp(gp_map_soln['log_Q_1']) 
    cadence_offset = np.linspace(0, lags-1, lags)
    tau = cadence_offset*offset
    w0 = 2*np.pi / rho 
    eta = np.sqrt(np.abs(1 - (1/(4*Q**2))))

    jitter_contribution = jitter**2 + np.mean(notransits['flux_err'])**2
    sho_kernel_1 = sigma**2 / (sigma**2 + jitter_contribution) * np.exp(-w0 * tau / (2*Q)) * (np.cos(eta * w0 * tau) + 1/(2*eta*Q)*np.sin(eta * w0 * tau))

    # SHO term 1 (Q < 1/2)

    sigma = np.exp(gp_map_soln['log_sigma_2'])
    rho = np.exp(gp_map_soln['log_rho_2']) 
    Q = np.exp(gp_map_soln['log_Q_2'])
    w0 = 2*np.pi / rho 
    eta = np.sqrt(np.abs(1 - (1/(4*Q**2))))

    sho_kernel_2 = sigma**2 / (sigma**2 + jitter_contribution) * np.exp(-w0 * tau / (2*Q)) * (np.cosh(eta * w0 * tau) + 1/(2*eta*Q)*np.sinh(eta * w0 * tau))

    kernel = sho_kernel_1 + sho_kernel_2

    fig, ax = plt.subplots()
    #acf_quarter = acf(lc_i['flux'] - np.mean(lc_i['flux']), nlags=499, missing='conservative')
    #ax.scatter(cadence_offset, acf_quarter - np.mean(acf_quarter[10:20]))
    plot_acf(notransits['flux'] - np.mean(notransits['flux']), lags=lags, use_vlines=False, ax=ax, missing='conservative')
    ax.scatter(cadence_offset, kernel, color='black')
    #ax.set_xlim(0,50)
    #ax.set_ylim(0.1,1)

def acf_plot(notransits, gp_map_soln, max_lag_days=10.2):
    # Read the cadence spacing from the data (works for long and short cadence)
    t = notransits['time']
    t = np.asarray(getattr(t, 'value', t), dtype=float)
    dt = np.median(np.diff(t))  # days
    lags = int(round(max_lag_days / dt))
    cadence_offset = np.arange(lags)
    tau = cadence_offset*dt

    # SHO term 1 (Q > 1/2)
    jitter = np.exp(gp_map_soln['log_jitter'])
    sigma_1 = np.exp(gp_map_soln['log_sigma_1'])
    rho = np.exp(gp_map_soln['log_rho_1'])
    Q = np.exp(gp_map_soln['log_Q_1'])
    w0 = 2*np.pi / rho
    eta = np.sqrt(np.abs(1 - (1/(4*Q**2))))
    shape_1 = np.exp(-w0 * tau / (2*Q)) * (np.cos(eta * w0 * tau) + 1/(2*eta*Q)*np.sin(eta * w0 * tau))

    # SHO term 2 (Q < 1/2)
    sigma_2 = np.exp(gp_map_soln['log_sigma_2'])
    rho = np.exp(gp_map_soln['log_rho_2'])
    Q = np.exp(gp_map_soln['log_Q_2'])
    w0 = 2*np.pi / rho
    # Written as two decaying exponentials so that nothing overflows
    f = np.sqrt(1 - 4*Q**2)
    a = w0 * tau / (2*Q)
    shape_2 = 0.5 * ((1 + 1/f) * np.exp(-a * (1 - f))
                     + (1 - 1/f) * np.exp(-a * (1 + f)))

    # Normalize by the total variance so the autocorrelation is 1 at zero lag
    jitter_var = jitter**2 + np.nanmean(notransits['flux_err']**2)
    total_var = sigma_1**2 + sigma_2**2 + jitter_var
    kernel = (sigma_1**2 * shape_1 + sigma_2**2 * shape_2) / total_var
    kernel[0] = 1.0  # white noise contributes only at zero lag

    # Put the flux on an evenly spaced grid, with NaN in the gaps
    flux = notransits['flux']
    flux = np.ma.filled(np.ma.asarray(getattr(flux, 'value', flux), dtype=float), np.nan)
    steps = np.maximum(1, np.round(np.diff(t) / dt)).astype(int)
    index = np.concatenate([[0], np.cumsum(steps)])
    gridded = np.full(index[-1] + 1, np.nan)
    gridded[index] = flux

    fig, ax = plt.subplots()
    plot_acf(gridded, lags=lags - 1, ax=ax, use_vlines=False, alpha=None,
             missing='conservative', markersize=2,
             fft=True)  # without fft, short cadence data is very slow
    ax.plot(cadence_offset, kernel, color='black', zorder=18)
    ax.set_xlabel("lag [cadences]")
    return fig, ax



def diagnostic_plots_refined(lc_final, param_lists, map_soln):
    system_name = param_lists['pl_name'][0][0:-2]
    
    t = lc_final["time"].value
    y = lc_final["flux"].value
    gp_mod = map_soln["gp_pred"]
    model = np.sum(map_soln["light_curves"], axis=-1)
    detrended_flux = y - gp_mod
    difference = detrended_flux - model 
    
    # Model/data comparison plot
    p = lc_final.scatter()
    plt.close()
    fig, ax = plt.subplots(figsize=(12,6))
    plt.plot(t,y,color='k',marker='o',ls='',label='data')
    plt.plot(t,difference,marker='o',ls='',color='green',label='difference')
    for i, l in enumerate(param_lists['pl_letter']):
        plt.plot(t, map_soln["light_curves"][:, i]+map_soln['mean'], label="planet {0} model".format(l))
    plt.xlabel(p.get_xlabel())
    plt.ylabel(p.get_ylabel())
    plt.xlim(min(lc_final.time.value), min(lc_final.time.value)+150)
    plt.legend(loc='lower left', fontsize=12)
    plt.show()

    # Cumulative distribution plot
    diff_sorted = np.sort(difference)
    N = len(diff_sorted)
    p = np.arange(N)
    f = lambda x: np.interp(x, p, diff_sorted)
    one_sigma_pos = f((0.8413)*N)
    one_sigma_neg = f((1-0.8413)*N)
    std_calculated = (one_sigma_pos - one_sigma_neg)/2
    norm_cdf = norm.cdf((diff_sorted - map_soln['mean'])/std_calculated)
    
    plt.plot(p, diff_sorted,label='residuals',color='deeppink',zorder=1)
    plt.plot(norm_cdf*N, diff_sorted, label='gaussian',color='k',zorder=0)
    plt.ylim(map_soln['mean']-5*std_calculated, map_soln['mean']+5*std_calculated)
    plt.xlabel("Frequency")
    plt.ylabel("Flux")
    plt.legend(fontsize=12)
    #plt.savefig('output/'+system_name+'/long/'+system_name+'_plots/diagnostic_plots_refined/cdf.png', dpi=300, bbox_inches="tight")
    
    # Residuals histogram plot
    fig, ax = plt.subplots(figsize=(7,5))
    h, bins = np.histogram(difference, bins=100)
    plt.hist(difference, bins=bins, density=True,color='cornflowerblue')
    plt.plot(bins, norm(map_soln['mean'], std_calculated).pdf(bins), linewidth=2, color='black',label='gaussian')
    plt.axvline(map_soln['mean']-(5*std_calculated),color='k', ls='dashed')
    plt.axvline(map_soln['mean']+(5*std_calculated),ls='dashed',color='k',label="5-sigma")
    plt.ylim(1e-6,1e5)
    plt.xlim(map_soln['mean']-(10*std_calculated), map_soln['mean']+(10*std_calculated))
    plt.yscale('log')
    plt.xlabel("Residuals")
    plt.ylabel("Probability")
    plt.legend(fontsize=12, loc='upper right')
    plt.tight_layout()
    #plt.savefig('output/'+system_name+'/long/'+system_name+'_plots/diagnostic_plots_refined/hist.png', dpi=300, bbox_inches="tight")
    
def trace_plots(output_folder, system_id, cadence, trace):
    az.rcParams["plot.max_subplots"] = 200
    axes = az.plot_trace(trace, compact=False, var_names=['mean', 't0', 'period', 'rho_star', 'r_star', 'u', 'depth', 'b', 'ror','r_p'])
    fig = axes.ravel()[0].figure
    fig.tight_layout()
    plt.show()

    _ = corner.corner(trace, var_names=['mean', 't0', 'period', 'rho_star', 'r_star', 'u', 'depth', 'b', 'ror','r_p'],show_titles=True, title_fmt='0.4f')
    plt.show()

def likelihood_folded_plots(trace, lc, texp):
    # Rebuild the individual light curves from the saved parameters 
    t = lc["time"].value
    y = lc['flux'].value
    yerr = lc['flux_err'].value

    names = ("period", "t0", "r_p", "b", "u", "r_star", "rho_star", "ecc", "omega")
    period_, t0_, r_p_, b_, u_, ecc_, omega_ = [
        tt.dvector(k) for k in ("period", "t0", "r_p", "b", "u", "ecc", "omega")
    ]
    r_star_, rho_star_ = tt.dscalar("r_star"), tt.dscalar("rho_star")

    # Placeholder values so Theano can check shapes; they don't affect results
    period_.tag.test_value = np.linspace(5.0, 25.0, 5)
    t0_.tag.test_value = np.linspace(1.0, 4.0, 5)
    r_p_.tag.test_value = np.full(5, 0.05)
    b_.tag.test_value = np.full(5, 0.3)
    u_.tag.test_value = np.array([0.3, 0.2])
    r_star_.tag.test_value = 1.0
    rho_star_.tag.test_value = 1.4
    ecc_.tag.test_value = np.full(5, 0.1)
    omega_.tag.test_value = np.zeros(5)
    t_ = tt.dvector("t")
    t_.tag.test_value = np.linspace(0.0, 10.0, 100)

    inputs = [t_, period_, t0_, r_p_, b_, u_, r_star_, rho_star_, ecc_, omega_]
    orbit = xo.orbits.KeplerianOrbit(
        period=period_, t0=t0_, b=b_, r_star=r_star_, rho_star=rho_star_,
        ecc=ecc_, omega=omega_)

    lc = xo.LimbDarkLightCurve(u_[0], u_[1]).get_light_curve(
        orbit=orbit, r=r_p_, t=t_, texp=texp)

    light_curve_func = theano.function(inputs, lc)

    post = trace.posterior.stack(sample=("chain", "draw"))
    max_samples = 1000
    if max_samples is not None and max_samples < post.sizes["sample"]:
        idx = np.random.default_rng(1).choice(
            post.sizes["sample"], max_samples, replace=False
        )
        post = post.isel(sample=idx)
    params = [post[k].transpose("sample", ...).values for k in names]
    samples = list(zip(*params))
    lcs = np.array([light_curve_func(t, *sample) for sample in samples])
    med_lcs = np.median(lcs, axis=0)  #

    if "mean" in post:
        mean = post["mean"].values
    else:
        print('No "mean" in trace; assuming a baseline of 1')
        mean = np.ones(post.sizes["sample"])


    for n, letter in enumerate("bcdef"):
        plt.figure()

        # Get the posterior median orbital parameters
        period_trace = trace.posterior["period"].values[:, :, n]
        p = np.median(period_trace)
        t0 = np.median(trace.posterior["t0"].values[:, :, n])

        # Remove all the other planets from the data
        other = np.sum(np.delete(med_lcs, n, axis=1), axis=1)

        # Plot the folded data
        x_fold = (t - t0 + 0.5 * p) % p - 0.5 * p
        y_planet = y - other
        plt.plot(x_fold, y_planet, ".k", label="data", zorder=-1000)

        # Evaluate every sample's model on a grid centered on its own transit time
        phase_lc = np.linspace(-0.3, 0.3, 500)
        model_samps = np.array([
            light_curve_func(sample[1][n] + phase_lc, *sample)[:, n]  # sample[1] is t0
            for sample in samples
        ])
        pred = np.percentile(model_samps + mean[:, None], [16, 50, 84], axis=0)

        # Plot the median model and the 16-84% interval
        plt.plot(phase_lc, pred[1], color="C1", label="model")
        art = plt.fill_between(
            phase_lc, pred[0], pred[2], color="C1", alpha=0.5, zorder=1000
        )
        art.set_edgecolor("none")

        plt.legend(fontsize=10, loc=4)
        plt.xlabel("time since transit [days]")
        plt.ylabel("de-trended flux")
        plt.title("planet {0}".format(letter))
        plt.xlim(-0.3, 0.3)
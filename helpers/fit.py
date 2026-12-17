import numpy as np
import exoplanet as xo
import pymc3 as pm
import pymc3_ext as pmx
import aesara_theano_fallback.tensor as tt
from celerite2.pymc3 import terms, GaussianProcess
from astropy.time import Time
import astropy.units as units
from astropy.units import Quantity
import platform
import multiprocessing
import plots


def gp(lc, param_lists, complicated_gp=False):

    with pm.Model() as model:

        # Gaussian process 
        if complicated_gp == True: 
            
            # A jitter term describing excess white noise
            log_jitter = pm.Normal("log_jitter", mu=np.log(np.mean(lc['flux_err'])), sd=2)
            
            # A term to describe the non-periodic variability
            log_sigma_1 = pm.Normal("log_sigma_1", mu=np.log(np.mean(lc['flux_err'])), sd=10)
            log_rho_1 = pm.Normal("log_rho_1", mu=np.log(1), sd=np.log(10))  
            log_Q_1 = pm.Normal("log_Q_1", mu=np.log(2), sd=np.log(2))
            
            log_sigma_2 = pm.Normal("log_sigma_2", mu=np.log(np.mean(lc['flux_err'])), sd=10)
            log_rho_2 = pm.Normal("log_rho_2", mu=np.log(1), sd=np.log(2))  
            log_Q_2 = pm.Normal("log_Q_2", mu=np.log(2), sd=np.log(2))
    
            # The parameters of the RotationTerm kernel
            """peak = plots.periodogram_lomb_scargle(lc)
            sigma_rot = pm.InverseGamma("sigma_rot", **pmx.estimate_inverse_gamma_parameters(1.0, 5.0))
            log_prot = pm.Normal("log_prot", mu=np.log(peak["period"]), sd=0.02)
            log_Q0 = pm.Normal("log_Q0", mu=0, sd=2)
            log_dQ = pm.Normal("log_dQ", mu=0, sd=2)
            f = pm.Uniform("f", lower=0.01, upper=1.0)"""
            
            # Set up the Gaussian Process model
            
            kernel = terms.SHOTerm(sigma=tt.exp(log_sigma_1), rho=tt.exp(log_rho_1), Q=tt.exp(log_Q_1))  
            
            kernel += terms.SHOTerm(sigma=tt.exp(log_sigma_2), rho=tt.exp(log_rho_2), Q=tt.exp(log_Q_2))  
            
            """kernel += terms.RotationTerm( 
                sigma=sigma_rot,
                period=tt.exp(log_prot),
                Q0=tt.exp(log_Q0),
                dQ=tt.exp(log_dQ),
                f=f)"""
            
            gaussian_vars = [log_jitter, log_sigma_1, log_rho_1, log_Q_1, log_sigma_2, log_rho_2, log_Q_2]
            #gaussian_vars = [log_jitter, log_sigma_gp, log_rho_gp, log_Q, sigma_rot, log_prot, log_Q0, log_dQ, f]
                
        else: 
            # A jitter term describing excess white noise
            log_jitter = pm.Normal("log_jitter", mu=np.log(np.mean(lc['flux_err'])), sd=2)
    
            # The standard deviation of the process
            # defined as sqrt(S0 * w0 * Q)
            # where S0 is related to the power when w = 0 
            # and w0 is the undamped angular frequency
            log_sigma_gp = pm.Normal("log_sigma_gp", mu=np.log(np.mean(lc['flux_err'])), sd=10)
        
            # the undamped period of the oscillator
            # 2pi / w0 
            log_rho_gp = pm.Normal("log_rho_gp", mu=np.log(15), sd=np.log(10)) # in days, constrain a little bit 
        
            log_Q = pm.Normal("log_Q", mu=np.log(2), sd=np.log(2)) # make larger 
    
            # GP model for the light curve
            kernel = terms.SHOTerm(sigma=tt.exp(log_sigma_gp),
                               rho=tt.exp(log_rho_gp),
                               Q=tt.exp(log_Q))
            
            gaussian_vars = [log_jitter, log_sigma_gp, log_rho_gp, log_Q]
            
        
        t = np.array(lc['time'].value)
        err = np.array(lc['flux_err'].value)
        gp = GaussianProcess(kernel, 
                             t=t, 
                             diag=lc['flux_err'].value**2 + tt.exp(2*log_jitter), 
                             quiet=False)
        
        gp.marginal("transit_obs", observed=lc['flux'].value - np.mean(lc['flux'].value))
        pm.Deterministic("gp_pred", gp.predict(lc['flux'].value - np.mean(lc['flux'].value)))
        
        freq = np.linspace(0.01,10,5000)
        pm.Deterministic("psd", kernel.get_psd(freq))
        
        # Optimize the MAP solution
        
        start = model.test_point

        map_soln = start
        map_soln = pmx.optimize(start=map_soln, vars=gaussian_vars[:len(gaussian_vars)//2]) 
        #map_soln = pmx.optimize(start=map_soln, vars=gaussian_vars[:len(gaussian_vars)//2+2]) 
        #map_soln = pmx.optimize(start=map_soln, vars=gaussian_vars[:len(gaussian_vars)//2+3]) 
        map_soln = pmx.optimize(start=map_soln, vars=gaussian_vars[len(gaussian_vars)//2:]) 
        map_soln = pmx.optimize(start=map_soln)
    
    return map_soln


def _to_unitless_day(data):
    if isinstance(data, Quantity):
        return data.to(units.day).value
    elif not np.isscalar(data):
        return np.asarray([_to_unitless_day(item) for item in data]).flatten()
    else:
        return data


def create_transit_windows(lc, period, transit_time, duration):
        """Returns a boolean array that is ``True`` during transits and
        ``False`` elsewhere.

        This method supports multi-planet systems by allowing ``period``,
        ``transit_time``, and ``duration`` to be array-like lists of parameters.

        Parameters
        ----------
        period : `~astropy.units.Quantity`, float, or array-like
            Period(s) of the transits.
        duration : `~astropy.units.Quantity`, float, or array-like
            Duration(s) of the transits.
        transit_time : `~astropy.time.Time`, float, or array-like
            Transit midpoint(s) of the transits.

        Returns
        -------
        transit_mask : np.array of bool
            Mask that flags transits. Mask is ``True`` where there are transits.

        """
        # Convert Quantity objects to floats in units "day"
        period = _to_unitless_day(period)
        duration = _to_unitless_day(duration)

        # If ``transit_time`` is a ``Quantity```, attempt converting it to a ``Time`` object
        if isinstance(transit_time, Quantity):
            transit_time = Time(transit_time, format=lc.time.format, scale=lc.time.scale)

        # Ensure all parameters are 1D-arrays
        period = np.atleast_1d(period)
        duration = np.atleast_1d(duration)
        transit_time = np.atleast_1d(transit_time)

        # Make sure all params have the same number of entries
        n_planets = len(period)
        if any(len(param) != n_planets for param in [duration, transit_time]):
            raise ValueError(
                "period, duration, and transit_time must have "
                "the same number of values."
            )

        # Initialize an empty cadence mask
        in_transit = np.empty(len(lc), dtype=bool)
        in_transit[:] = False

        # Create the transit mask
        for per, dur, tt in zip(period, duration, transit_time):
            if isinstance(tt, Time):
                # If a `Time` is passed, ensure it has the right format & scale
                tt = Time(tt, format=lc.time.format, scale=lc.time.scale).value
            hp = per / 2.0
            in_transit |= np.abs((lc.time.value - tt + hp) % per - hp) < 5 * dur

        return in_transit


def optimize_model(lc, initial_guesses, gp_map_soln, cadence='long', u_init=[0.3, 0.2], start=None, use_mass=True, log_density=False, impact_param=True, include_depth=True, log_depth=True, complicated_gp=False):
    """Optimize a transit model to fit some data

    Parameters
    ----------
    lc : :class:`~lightkurve.Lightcurve`
        The lightcurve data
    initial_guesses : `dict`
        Dictionary of initial guesses
    texp : `float`, optional
        Exposure time, by default 0.5/24
    u_init : `list`, optional
        Initial limb darkening guesses, by default [0.3, 0.2]

    Returns
    -------
    model
        PyMC3 model
    map_soln : `dict`
        Dictionary of optimized parameters
    """
    n_planets = len(initial_guesses["pl_orbper"])
    t0s_bkjd = Time(initial_guesses["pl_tranmid"], format="jd").bkjd
    mass_star = np.array(initial_guesses['berger_mass'])[0]
    mass_ratios = np.array(initial_guesses['mass_ratios']).reshape(n_planets,1)
    depths = np.array(initial_guesses['pl_trandep'])/100
    
    if cadence == 'long':
        texp = 1800*units.s.to(units.day)
        oversample = 30
    elif cadence == 'short':
        texp = 60*units.s.to(units.day)
        oversample = 1 

    with pm.Model() as model:
        # The baseline flux
        mean = pm.Normal("mean", mu=1.0, sd=0.1) 

        # The time of a reference transit for each planet
        t0 = pm.Normal("t0", mu=t0s_bkjd, sd=0.05, shape=n_planets) 

        # The log period; also tracking the period itself
        logP = pm.Normal("logP", mu=np.log(initial_guesses["pl_orbper"]), sd=0.01, shape=n_planets) 
        period = pm.Deterministic("period", tt.exp(logP))

        # The Kipping (2013) parameterization for quadratic limb darkening parameters
        # An uninformative prior for quadratic limb darkening parameters, flat distribution 
        # u1 (scalar) – The first limb darkening coefficient
        # u2 (scalar) – The second limb darkening coefficient
        u = xo.distributions.QuadLimbDark("u", testval=u_init)
        model_lightcurve = xo.LimbDarkLightCurve(u[0], u[1])
        
        # stellar density 
        initial_dens = initial_guesses["st_dens"][0] if initial_guesses["berger_dens"][0] == -1.0\
            else initial_guesses["berger_dens"][0]
        
        if log_density == True:
            print('drawing lognormal prior for stellar density')
            log_rho_star = pm.Normal("log_rho_star",mu=np.log(initial_dens), sd=1)
            rho_star = pm.Deterministic("rho_star", tt.exp(log_rho_star))
            
            system_vars = [log_rho_star]
            
        else: 
            print('drawing normal prior for stellar density')
            rho_star = pm.Normal("rho_star",mu=initial_dens, sd=1)
            xo.units.with_unit(rho_star, (units.g/(units.cm**3)))
            
            system_vars = [rho_star]
        
        # calculating the stellar radius from density and mass 
        if use_mass == True: 
            print('calculating the stellar radius from density and mass')
            r_star = pm.Deterministic("r_star", (((mass_star/rho_star)/((4/3)*np.pi))**(1/3)) * ((units.solMass / (units.g/units.cm**3))**(1/3)).to(units.solRad))

        else: 
            print('drawing normal distribution prior for stellar radius')
            r_star = pm.Normal("r_star", mu=initial_guesses["st_rad"][0], sd=0.1)
            system_vars.extend([r_star])
            
            
        # Let the eccentricity float, and use the eccentricity distribution
        # from https://arxiv.org/abs/1807.00549 as our prior 
        ecs = pmx.UnitDisk("ecs", testval=0.01*np.ones((2, n_planets)), shape=(2, n_planets))
        ecc = pm.Deterministic("ecc", tt.sum(ecs**2, axis=0)) #0*np.ones(n_planets) 
        # omega calc from e_x and e_y 
        omega = pm.Deterministic("omega", tt.arctan2(ecs[1], ecs[0])) #np.pi/2*np.ones(n_planets) 
        # sigma_ecc = pm.Uniform("sigma_ecc", lower=0, upper=1)

        # xo.eccentricity.vaneylen19("ecc_prior", multi=True, shape=n_planets, fixed=True, observed=ecc)
        # Alternative choice:
        #xo.eccentricity.kipping13("ecc_prior", fixed=True, observed=ecc, shape=n_planets)
        system_vars.extend([ecs]) 
        
        if impact_param == True:
            print('using impact parameter')

            if include_depth == True:
                print('calculating ror from depth and uniform distribution of b')
            
                if log_depth == True: 
                    print('drawing log normal prior for transit depth')
                    log_depth = pm.Normal("log_depth", mu=np.log(depths), sd=1.0, shape=n_planets)
                    depth = pm.Deterministic("depth", tt.exp(log_depth))
                
                    system_vars.append(log_depth)
                
                else: 
                    print('drawing normal prior for transit depth')
                    depth = pm.Normal("depth", mu=depths, sd=2.0, shape=n_planets)
                
                    system_vars.append(depth)
            
                b = pm.Uniform("b", lower=0, upper=1, shape=n_planets, testval=initial_guesses["pl_imppar"])
        
                ror = pm.Deterministic("ror", model_lightcurve.get_ror_from_approx_transit_depth(depth, b))
                        
            else:
                print('calculating b from uniform distribution of ror')
                ror = pm.Uniform("ror", lower=0.001, upper=0.1, shape=n_planets, testval=initial_guesses["pl_ratror"])
        
                # the impact parameter, uniformly distributed between 0 and 1+ror, where ror is the radius ratio between planet and star
                b = xo.distributions.ImpactParameter("b", ror=ror, shape=n_planets, testval=initial_guesses["pl_imppar"]) 
            
            
            system_vars.extend([b, t0, mean, logP, ror, u])
        
            # the radius of the orbiting body, in units of solar radii 
            r_p = pm.Deterministic('r_p', ror*r_star)
            
            orbit = xo.orbits.KeplerianOrbit(period=period, t0=t0, b=b, r_star=r_star, rho_star=rho_star, ecc=ecc, omega=omega)

        # Compute the model light curve using starry
        light_curves = model_lightcurve.get_light_curve(
            orbit=orbit, r=r_p, t=lc["time"].value, texp=texp*units.day, oversample=oversample)
        light_curve = tt.sum(light_curves, axis=-1) + mean 

        # Here we track the value of the model light curve for plotting purposes
        pm.Deterministic("light_curves", light_curves)  # try to remove this to speed things 
        
        position_vector = tt.stack(orbit.get_planet_position(t0[0]), axis=1) 
        velocity_vector = tt.stack(orbit.get_planet_velocity(t0[0]), axis=1)
        pm.Deterministic('position_vector', position_vector)
        pm.Deterministic('velocity_vector', velocity_vector)
        # center of mass or star? 
        r_x, r_y, r_z = position_vector[:,0], position_vector[:,1], position_vector[:,2]
        v_x, v_y, v_z = velocity_vector[:,0], velocity_vector[:,1], velocity_vector[:,2]
        c_x = tt.sub(tt.mul(r_y*v_z), tt.mul(r_z*v_y))
        pm.Deterministic('c_x', c_x)
        c_y = tt.sub(tt.mul(r_z*v_x), tt.mul(r_x*v_z))
        pm.Deterministic('c_y', c_y)
        c_z = tt.sub(tt.mul(r_x*v_y), tt.mul(r_y*v_x))
        pm.Deterministic('c_z', c_z)
        h_vector = tt.stack([c_x,c_y,c_z], axis=1) # normalized angular momentum vector
        pm.Deterministic('h_vector', h_vector)

        L = tt.mul(mass_ratios*h_vector) # angular momentum vector 
        pm.Deterministic('L', L)
        L_tot = tt.sum(L, axis=0) # total angular momentum 
        pm.Deterministic('L_tot', L_tot)

        L_norm = L / tt.sqrt(tt.sum(L**2, axis=1, keepdims=True))
        pm.Deterministic('L_norm', L_norm)
        L_tot_norm = L_tot / tt.sqrt(tt.sum(L_tot**2))
        pm.Deterministic('L_tot_norm', L_tot_norm)

        # Find angle between the angular momentum of each planet (L) and vector sum (L_tot)
        dot_product = tt.dot(L_norm, L_tot_norm)
        pm.Deterministic('dot_product', dot_product)
        i_mk = tt.arccos(tt.clip(dot_product, -1.0, 1.0))
        pm.Deterministic('i_mk', i_mk)

        # put together AMD 
        mass_ratios = mass_ratios.reshape(-1)
        a = np.array(initial_guesses['pl_orbsmax'])
        # convert from period, or might not make a difference 
        Lambda = mass_ratios*tt.sqrt(a)
        pm.Deterministic('Lambda', Lambda)
        Lambda_tot = tt.sum(Lambda)
        pm.Deterministic('Lambda_tot', Lambda_tot)
        AMD = Lambda * (1.0 - (tt.sqrt(1.0 - ecc**2) * tt.cos(i_mk)))
        pm.Deterministic('AMD', AMD)
        AMD_tot = tt.sum(AMD)
        pm.Deterministic('AMD_tot', AMD_tot)
        AMD_final = AMD_tot / Lambda_tot 
        pm.Deterministic('AMD_final', AMD_final)

        sigma_AMD = pm.Uniform("sigma_AMD", lower=0, upper=0.1)
        # instead of uniform, can use a log uniform prior for sigma_AMD 
        pm.Potential('AMD_prior', pm.logp(pm.HalfNormal.dist(sigma=sigma_AMD), AMD_final)) # double check this is set to zero mean 
        system_vars.extend([AMD_final, sigma_AMD])

        # Gaussian process 
        if complicated_gp == True: 
            # A jitter term describing excess white noise
            log_jitter = gp_map_soln['log_jitter']
            
            # A term to describe the non-periodic variability
            log_sigma_1 = gp_map_soln['log_sigma_1']
            log_rho_1 = gp_map_soln['log_rho_1']
            log_Q_1 = gp_map_soln['log_Q_1']
            
            log_sigma_2 = gp_map_soln['log_sigma_2']
            log_rho_2 = gp_map_soln['log_rho_2']
            log_Q_2 = gp_map_soln['log_Q_2']
            
            # Set up the Gaussian Process model
            
            kernel = terms.SHOTerm(sigma=tt.exp(log_sigma_1), rho=tt.exp(log_rho_1), Q=tt.exp(log_Q_1))  
            kernel += terms.SHOTerm(sigma=tt.exp(log_sigma_2), rho=tt.exp(log_rho_2), Q=tt.exp(log_Q_2))
                
        else: 
            # A jitter term describing excess white noise
            log_jitter = gp_map_soln["log_jitter"]
    
            # The standard deviation of the process
            # defined as sqrt(S0 * w0 * Q)
            # where S0 is related to the power when w = 0 
            # and w0 is the undamped angular frequency
            log_sigma_gp = gp_map_soln["log_sigma_gp"]
        
            # the undamped period of the oscillator
            # 2pi / w0 
            log_rho_gp = gp_map_soln["log_rho_gp"]
        
            log_Q0 = gp_map_soln["log_Q0"]
    
            # GP model for the light curve
            kernel = terms.SHOTerm(sigma=tt.exp(log_sigma_gp),
                               rho=tt.exp(log_rho_gp),
                               Q=tt.exp(log_Q0))
        
        t = np.array(lc['time'].value)
        gp = GaussianProcess(kernel, 
                             t=t, 
                             diag=lc['flux_err'].value**2 + tt.exp(2*log_jitter), 
                             quiet=True)
        
        # Compute the Gaussian Process likelihood and add it into the
        # the PyMC3 model as a "potential"
        gp.marginal("transit_obs", observed=lc['flux'].value - light_curve)
        pm.Deterministic("gp_pred", gp.predict(lc['flux'].value - light_curve))
        
        # Optimize the MAP solution
    
        if start is None:
            start = model.test_point

        map_soln = start
        map_soln = pmx.optimize(start=map_soln, vars=system_vars[:len(system_vars)//2]) 
        map_soln = pmx.optimize(start=map_soln, vars=system_vars[len(system_vars)//2:]) 
        #map_soln = pmx.optimize(start=map_soln, vars=ecc)
        #map_soln = pmx.optimize(start=map_soln, vars=[ecc, sigma_AMD, AMD_final])
        map_soln = pmx.optimize(start=map_soln)
        
    
    _, mask = plots.plot_fittedlightcurves(lc, initial_guesses, map_soln)
    plots.folded_plots(lc, initial_guesses, map_soln)
    
    return map_soln, model, mask 

def sample_posteriors(
    model,
    map_soln,
    tune=1500,
    draws=1000,
    target_accept=0.97,
    cores=1 if platform.system() == "Darwin" else 12,
    chains=12):
    """Sample the posteriors of a given model

    Parameters
    ----------
    model
        PyMC3 Model
    map_soln : `dict`
        Dictionary of optimised parameters
    tune : `int`, optional
        How many tuning steps, by default 1500
    draws : `int`, optional
        How many draws, by default 1000
    cores : `int`, optional
        How many cores to use, by default 6
    chains : `int`, optional
        How many chains to run, by default 2
    target_accept : `float`, optional
        Acceptance rate, from 0 to 1, by default 0.97


    Returns
    -------
    trace : arviz.InferenceData
        Sampled posteriors
    """
    with model:
        trace = pmx.sample(
            tune=tune,
            draws=draws,
            start=map_soln,
            cores=cores,
            chains=chains,
            target_accept=target_accept,
            return_inferencedata=True,
            idata_kwargs=dict(log_likelihood=False),
            mp_ctx=multiprocessing.get_context("forkserver"),
        )

    return trace

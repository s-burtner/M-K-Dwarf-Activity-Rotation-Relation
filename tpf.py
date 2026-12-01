#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jun 14 15:20:21 2023

@author: sburt03
"""

import lightkurve as lk
import numpy as np
from astropy.coordinates import SkyCoord
import matplotlib.pylab as plt
import os
import pandas as pd
from urllib.error import HTTPError
import requests
import time
from lightkurve.correctors import RegressionCorrector
from lightkurve.correctors import DesignMatrix
from astropy.table import Table, vstack, join



#--------------------------------Functions----------------------------------------
def dm_nan_remove(dm,nans,dmi):
   # for i in range(dm.shape[1]):          # remove nans from dm - problem here with indexing/key error
        #print(i)
    dm_i = np.delete(np.array(dmi),nans[0])
    #print(len(dm_i))
    return(dm_i)
#----------------------------------------------------------------------------------

#base = os.path.dirname(os.path.realpath(__file__))
#base = 'C:\Users\emmag\Dropbox\EDR3_files\LCS2'
#print(base)



df_s2 = pd.read_csv('good_tpf.csv', header=0, sep = ',')
#filename1 = base+'/Periods2.txt'

ra = np.array(df_s2['ra'])
dec = np.array(df_s2['dec'])
specid = np.array(df_s2['spec_ids'])
threshold = np.array(df_s2['threshold'])

#print(len(ra))
#print(len(dec))
#print(len(specid))

# Create coordinates using SkyCoord
coords = SkyCoord(ra,dec,unit='deg')
#print(coords)

errors = []
# Dataframe to save periods and ids to
df = pd.DataFrame()
#df["specid"] = np.zeros(len(ra), dtype = str)
#df['period'] = np.zeros(len(ra), dtype = str)



for i in range(0,len(df_s2)):
    
    print(i)
    # Search for TESS full-frame image
    #search_result = lk.search_tesscut(coords[i])
    print(specid[i])
    #print(coords[i])
    

    try:
        tpf_cutout = lk.search_tesscut(coords[i]).download(cutout_size=(6, 6), quality_bitmask='default')
        aper = tpf_cutout.create_threshold_mask(threshold = threshold[i])
        tpf_cutout.plot(aperture_mask=aper)
        name = str(specid[i]) +'-tpf.png'
        plt.savefig(name)
    
        tpf_cutout.plot_pixels(aperture_mask = aper)
        name2 = str(specid[i]) + '-pbp.png'
        plt.savefig(name2)
        uncorrected_lc = tpf_cutout.to_lightcurve(aperture_mask=aper)

        # Make a design matrix and pass it to a linear regression corrector
        dm = DesignMatrix(tpf_cutout.flux[:, ~aper], name='regressors').pca(5)
        # Remove nan values from flux and time arrays
        nan_idx = np.isnan(uncorrected_lc.flux)
        nans = np.where(nan_idx == True)

        uncorrected_lc = uncorrected_lc.remove_nans()

        #for i in range(len(nans[0])):         # remove nans from time arrays
        #    j = nans[0][i]
        #    np.delete(uncorrected_lc.time, j)

        dm0 = dm_nan_remove(dm,nans,dm[0])
        dm1 = dm_nan_remove(dm,nans,dm[1])
        dm2 = dm_nan_remove(dm,nans,dm[2])
        dm3 = dm_nan_remove(dm,nans,dm[3])
        dm4 = dm_nan_remove(dm,nans,dm[4])

        dm_combine = np.transpose(np.array([dm0,dm1,dm2,dm3,dm4]))
        dm_corrected = DesignMatrix(dm_combine, name='regressors').append_constant()


        #uncorrected_lc.plot()

        #plt.plot(uncorrected_lc.time.value,uncorrected_lc.flux)
        #print(len(uncorrected_lc.time))
        #print(len(uncorrected_lc.flux))

        rc = RegressionCorrector(uncorrected_lc)
        corrected_ffi_lc = rc.correct(dm_corrected)

        # Optional: Remove the scattered light, allowing for the large offset from scattered light
        corrected_ffi_lc = uncorrected_lc - rc.model_lc + np.percentile(rc.model_lc.flux, 5)
        mean_f = np.mean(corrected_ffi_lc.flux)
        
        corrected_ffi_lc = corrected_ffi_lc.remove_outliers(sigma = 3)
        
        
        
        if mean_f.value > 40:
        
            corrected_ffi_lc = corrected_ffi_lc.normalize()
            t = Table(corrected_ffi_lc)

            dfw = pd.DataFrame()
            dfw['t'] = t[0][:]
            dfw['f'] = t[1][:]
            name = specid[i] + '.csv'
            dfw.to_csv(name)
        
    except lk.search.SearchError:
        pass
    except AttributeError:
        pass
        #This is because some of the images are on the edge of the chip I beleive
    except ValueError:
        pass
    except KeyError:

        pass
    except IndexError:
        pass
    except UnboundLocalError:
        pass
    except AssertionError:
        pass
    except (HTTPError, requests.exceptions.Timeout, requests.exceptions.ConnectionError, requests.exceptions.ChunkedEncodingError) as e:
        print('Connection Error, Time for a drink')
        time.sleep(60)
        print('Drink break over')
        print('')
        
        
        
        
        
        
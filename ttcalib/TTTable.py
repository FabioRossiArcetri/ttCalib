from configparser import ConfigParser

import numpy as np
from math import *

from scipy.interpolate import griddata
from sklearn.utils.extmath import cartesian

def getDataFileName(n):
    return n


class TTTable():

    def table_function_A1(self, x, y):
        return self.tt_table_A1_raw[y, x]
    def table_function_A2(self, x, y):
        return self.tt_table_A2_raw[y, x]
    def table_function_ph(self, x, y):
        return self.tt_table_ph_raw[y, x]

    def __init__(self, file_name, configfile='TipTilt.ini'):
        
        self.configfile = configfile
        parser = ConfigParser()        
        parser.read( getDataFileName( configfile) )               
        self._global_fmin   = eval(parser.get('tiptilt', 'MIN_FREQ'))
        self._maxVolt   = eval(parser.get('tiptilt', 'MAX_VOLT'))
        self._minVolt   = eval(parser.get('tiptilt', 'MIN_VOLT'))
        self.filename = file_name
        self.symData = np.load(self.filename, allow_pickle=True).item()
        self.radius_vec    = self.symData["amp"]
        self.frequency_vec = self.symData["freq"]
        self.tt_table      = self.symData["tab"]
        self.tt_table_A1_raw = self.tt_table[0].T
        self.tt_table_A2_raw = self.tt_table[1].T
        self.tt_table_ph_raw = self.tt_table[2].T
        self.tt_table_defect_raw = self.tt_table[3].T
        self.tt_table_diam_raw = self.tt_table[4].T
        radius_vec_len = self.radius_vec.shape[0]
        freq_vec_len = self.frequency_vec.shape[0]
        self.points = cartesian([self.radius_vec, self.frequency_vec])
        points_idx = cartesian([range(len(self.radius_vec)), range(len(self.frequency_vec)) ])
        self.values_A1 = self.table_function_A1(points_idx[:,0], points_idx[:,1])
        self.values_A2 = self.table_function_A2(points_idx[:,0], points_idx[:,1])
        self.values_ph = self.table_function_ph(points_idx[:,0], points_idx[:,1])

    def get_values(self, radius, frequency, bestEffort=False ):

        if frequency<self.frequency_vec[0] and frequency>=self._global_fmin:
            frequency=self.frequency_vec[0]

        # Special case for zero amplitude
        if radius==0:
            return (0,0,90)

        frequency = 1.00001 * min(self.frequency_vec) + (frequency - min(self.frequency_vec)) * 0.999
        radius = 1.00001 * min(self.radius_vec) + (radius - min(self.radius_vec)) * 0.999
        grid_y, grid_x  = np.mgrid[ frequency:frequency:1j, radius:radius:1j ]
        all_grids = (grid_x, grid_y)
        
        grid_z1 = griddata(self.points, self.values_A1, all_grids, method='linear')
        A1 = grid_z1[0][0]
        grid_z1 = griddata(self.points, self.values_A2, all_grids, method='linear')
        A2 = grid_z1[0][0]
        grid_z1 = griddata(self.points, self.values_ph, all_grids, method='linear')
        ph = grid_z1[0][0]

        if ( bestEffort and (isnan(A1) or isnan(A2) or isnan(ph)) ):
            ii = 0
            frequency = min(2000, frequency)
            frequency = max(100, frequency)

            grid_y1, grid_x1  = np.mgrid[ frequency:frequency:1j, 1.0:30.1:1.0 ]
            all_grids1 = (grid_x1, grid_y1)

            grid_z11 = griddata(self.points, self.values_A1, all_grids1, method='linear')
            vv =  grid_z11[0]
            valid_i = np.argwhere(np.isfinite(vv))
            i_max = np.max(valid_i)
            i_min = np.min(valid_i)
            if (radius>2.0):
                ii = i_max
            else:
                ii = i_min
            A1 = vv[ii]

            grid_z11 = griddata(self.points, self.values_A2, all_grids1, method='linear')
            vv =  grid_z11[0]
            valid_i = np.argwhere(np.isfinite(vv))
            i_max = np.max(valid_i)
            i_min = np.min(valid_i)
            if (radius>2.0):
                ii = i_max
            else:
                ii = i_min
            A2 = vv[ii]

            grid_z11 = griddata(self.points, self.values_ph, all_grids1, method='linear')
            vv =  grid_z11[0]
            valid_i = np.argwhere(np.isfinite(vv))
            i_max = np.max(valid_i)
            i_min = np.min(valid_i)
            if (radius>2.0):
                ii = i_max
            else:
                ii = i_min
            ph = vv[ii]

            print("Applying setting for " + str(ii+1) + " lambda/D as a best effort for " + str(radius) + " lambda/D.")

        return (A1, A2, ph)

    def validate_input(self, radius, frequency):
        if radius<self.radius_vec[0] or radius>self.radius_vec[-1]:
            return "radius out of range. Should be in the interval %s, %s" % (self.radius_vec[0], self.radius_vec[-1])
        if frequency<self.frequency_vec[0] or frequency>self.frequency_vec[-1]:
            return "frequency out of range. Should be in the interval %s, %s" % (self.frequency_vec[0], self.frequency_vec[-1])
        return ""


if __name__ == "__main__":
    ttCalib = TTTable('calib.npy')
    print(ttCalib.get_values(20, 200.0, True))
    print()
    print(ttCalib.get_values(0.5, 500.0, True))
    print()
    print(ttCalib.get_values(20.0, 300.0, True))
    print(ttCalib.get_values(50.0, 200.0))
    print()
    print(ttCalib.get_values(6, 2001.0, True))

                
            
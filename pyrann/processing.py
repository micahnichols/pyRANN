from __future__ import annotations
import numpy as np
import numpy.typing as npt
from typing import Union, Optional
from collections.abc import Callable
from . import calibration
from .load import load
from .system import system
from .series import series
import pandas as pd
import os
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from bokeh.models import Legend, LegendItem, LinearColorMapper, ColorBar
# from bokeh.palettes import Viridis256
import bokeh.plotting as bpl
from bokeh.transform import transform
import matplotlib.colors as plc
import matplotlib.pyplot as plt
import colorcet.plotting
from bokeh.models import RangeSlider, CustomJS
from bokeh.layouts import column
import importlib.util
import importlib

class processing:
    """
    A class to obtain atomic descriptors for RANN, MTP, and GAP formalisms. Also used to 
    investigate and refine databases and metaparameters for MLIPs

    Parameters
    ----------
    input_file
        The name (relative path) of the file that contains the ML potential information.
    formalism
        The formalism of the ML potential under investigation. Current options are RANN, MTP, and GAP (or SOAP).
        If not provided, it tries to infer based on input_file extension.
    """

    def __init__(self,
                 input_file: str,
                 formalism: Optional[Union[str, None]] = None):
        relative_base = Path('.')
        files = list(relative_base.rglob(input_file))
        if Path(input_file) not in files:
            raise ValueError('Cannot find the provided input_file. Please provide the relative path.')
        else:
            self.input_file = input_file
        if formalism is None:
            input_ext = input_file.lower().split('.')[-1]
            if input_ext == 'nn' or input_ext == 'rann' or input_ext == 'input':
                formalism = 'rann'
            elif input_ext == 'mtp':
                formalism = 'mtp'
            elif input_ext == 'xml' or input_ext == 'gap' or input_ext == 'soap':
                formalism = 'soap'
        else:
            formalism = formalism.lower()
            formalisms = ['rann', 'nn', 'mtp', 'xml', 'soap', 'gap']
            if formalism not in formalisms:
                raise ValueError('The provided formalism is not currently accepted. '
                'Accepted formalisms are "RANN", "MTP", and "SOAP".')
            else:
                if formalism == 'nn' or formalism == 'rann' or formalism == 'input':
                    formalism = 'rann'
                elif formalism == 'mtp':
                    formalism = 'mtp'
                elif formalism == 'xml' or formalism == 'gap' or formalism == 'soap':
                    formalism = 'soap'
        self.formalism = formalism
        self.features = np.zeros((100,100))
        self.global_sim_num = np.zeros(100)
        # self.ntypes = 1

    @property
    def input_file(self) -> str:
        """
        Returns a string representation of the input file.

        Returns
        -------
        str
            A string representation of the input file.
        """
        return self.__input_file

    @input_file.setter
    def input_file(self, value: str):
        """
        Sets the input file for the processing class.

        Parameters
        ----------
        value
            Relative path of the input file.

        Raises
        ------
        ValueError
            If the input file cannot be found.
        """
        relative_base = Path('.')
        files = list(relative_base.rglob(value))
        if Path(value) not in files:
            raise ValueError('Cannot find the provided input_file. Please provide the relative path.')
        else:
            self.__input_file = value

    @property
    def formalism(self) -> str:
        """
        Returns the current formalism.

        Returns
        -------
        str
            The current formalism.
        """
        return self.__formalism

    @formalism.setter
    def formalism(self, value: Union[str, None] = None):
        """
        Sets the formalism for the processing class.

        Parameters
        ----------
        value
            The formalism of the ML potential under investigation. Current options are RANN, MTP, and GAP (or SOAP).
            If not provided, it tries to infer based on input_file extension.

        Raises
        ------
        ValueError
            If the provided formalism is not accepted. Currently accepted formalisms are "RANN", "MTP", and "GAP".
        """
        if value is None:
            input_ext = self.input_file.lower().split('.')[-1]
            if input_ext == 'nn' or input_ext == 'rann':
                formalism = 'rann'
            elif input_ext == 'mtp':
                formalism = 'mtp'
            elif input_ext == 'xml' or input_ext == 'soap' or input_ext == 'gap':
                formalism = 'soap'
        else:
            formalism = value.lower()
            formalisms = ['rann', 'nn', 'mtp', 'xml', 'soap', 'gap']
            if formalism not in formalisms:
                raise ValueError('The provided formalism is not currently accepted. '
                'Accepted formalisms are "RANN", "MTP", and "SOAP".')
            else:
                if formalism == 'nn' or formalism == 'rann':
                    formalism = 'rann'
                elif formalism == 'mtp':
                    formalism = 'mtp'
                elif formalism == 'xml' or formalism == 'soap' or formalism == 'gap':
                    formalism = 'soap'

        self.__formalism = formalism

    @property
    def features(self) -> np.ndarray:
        """
        Returns the features

        Returns
        -------
        np.ndarray
            Features of shape (natoms, nfeatures)
        """
        return self.__features
    @features.setter
    def features(self, value: npt.ArrayLike):
        """
        Sets the features for the class. Features should be of shape
        (natoms, nfeatures) where natoms is the number of atoms in 
        the database and nfeatures is the length of each feature
        vector.

        Parameters
        ----------
        value
            Features array of shape (natoms, nfeatures).
        """
        self.__features = value

    @property
    def global_sim_num(self) -> np.ndarray:
        """
        Returns array of the global simulation number each atom belongs to.

        Returns
        -------
        np.ndarray
            1-D array of global simulation numbers each atom belongs to.
        """
        return self.__global_sim_num

    @global_sim_num.setter
    def global_sim_num(self, value: npt.ArrayLike):
        """
        Sets the global simulation number for each atom

        Parameters
        ----------
        value
            1-D array of global simulation numbers that each atom belongs to
        """
        global_sim_num = np.asarray(value)
        assert global_sim_num.ndim == 1, "global_sim_num array must be 1-dimensional"
        self.__global_sim_num = global_sim_num

    @property
    def local_sim_num(self) -> np.ndarray:
        """
        Returns 1-D array of local (within-file) simulation numbers for each atom.

        Returns
        -------
        np.ndarray
            1-D array of local simulation numbers for each atom
        """
        return self.__local_sim_num

    @local_sim_num.setter
    def local_sim_num(self, value: npt.ArrayLike):
        """
        Sets the local simulation number for each atom

        Parameters
        ----------
        value
            1-D array of local simulation numbers for each atom.
        """
        local_sim_num = np.asarray(value)
        assert local_sim_num.ndim == 1, "local_sim_num array must be 1-dimensional"
        self.__local_sim_num = local_sim_num

    @property
    def local_id(self) -> np.ndarray:
        """
        Returns the local (within-simulation) atom id for each atom.

        Returns
        -------
        np.ndarray
            1-D array of local atom ids.
        """
        return self.__local_id

    @local_id.setter
    def local_id(self, value: npt.ArrayLike):
        """
        Sets the local (within-simulation) id for each atom

        Parameters
        ----------
        value
            1-D array of atom ids
        """
        local_id = np.asarray(value)
        assert local_id.ndim == 1, "local_id array must be 1-dimensional"
        self.__local_id = local_id

    @property
    def ntypes(self) -> int:
        """
        Returns the number of element types defined by the MLP

        Returns
        -------
        int
            Integer value of the number of element types defined in 
            the MLP
        """
        if hasattr(self, 'formalism') and hasattr(self, 'input_file'):
            with open(self.input_file, 'r') as f:
                for line_num, line in enumerate(f):
                    if self.formalism == 'rann' and line.startswith('atomtypes:'):
                        types = f.readline().strip().split()
                        ntypes = len(types)
                        break
                    elif self.formalism == 'mtp' and line.startswith('species_count'):
                        ntypes = int(line.strip().split()[-1])
                        break
            self.__ntypes = ntypes
            return self.__ntypes
        else:
            raise ValueError('Please define an MLP formalism and/or input script')

    # @ntypes.setter
    # def ntypes(self):
    #     """
    #     Sets the number of element types defined by the MLP
    #     """
    #     with open(self.input_file, 'r') as f:
    #         for line_num, line in enumerate(f):
    #             if self.formalism == 'rann' and line.startswith('atomtypes:'):
    #                 types = f.readline().strip().split()
    #                 ntypes = len(types)
    #                 break
    #             elif self.formalism == 'mtp' and line.startswith('species_count'):
    #                 ntypes = int(line.strip().split()[-1])
    #                 break
    #     print(f'\n\npyrann {ntypes = }\n\n')
    #     self.__ntypes = ntypes

    def get_features(self,
                     standardize: Optional[bool] = True,
                     file_fmt: Optional[Union[str, None]] = None,
                     **kwargs
                     ):
        """
        Calculates and sets the features for the current formalism and input file.
        Also gets and sets filenames, global simulation numbers, local simulation numbers,
        and atom ids for the current formalism and input_file.

        Parameters
        ----------
        standardize
            True if the features need to be standardized using StandardScalar
        file_fmt
            File format for the structures to be investigated. 
            Only neccessary if the file format does not match the default
            file format of the current formalism. The files will be 
            converted to support the current set formalism. If formalism is GAP,
            structures and file_fmt must be in a support pyRANN format. See "load"
            for supported formats.
        **kwargs
            Any other necessary arguments needed for the current
            formalism. Currently, the only time this should be used is 
            to provide the element symbol(s) if the formalism uses soap
            descriptors (i.e. symbol='Mg').

        Notes
        -----
        features, filenames, global_sim_num, local_id, and local_sim_num attributes
        are set after calling this function. 
        """

        path = os.getcwd()
        allowed_kwargs = {'symbol', 'symbols'}
        unexpected_keys = set(kwargs.keys()) - allowed_kwargs
        if unexpected_keys:
            raise TypeError(f'Unexpected keyword argument(s): {", ".join(unexpected_keys)}')
        if kwargs.get('symbol'):
            good_arg = kwargs.get('symbol')
        elif kwargs.get('symbols'):
            good_arg = kwargs.get('symbols')
            assert isinstance(good_arg, list) or isinstance(good_arg, np.ndarray),\
            'Symbols must be given as list or array. If there is only one symbol,\
                    use "symbol" instead of "symbols".'
            good_arg = np.asarray(good_arg)

        if file_fmt:
            fmts = ['dump', 'cfg', 'dat', 'data', 'poscar']
            if file_fmt.lower() not in fmts:
                raise ValueError('Supported formats are cfg, LAMMPS data, LAMMPS dump, and poscar')
            else:
                # series_list = []
                if file_fmt.lower() == 'dump' or file_fmt.lower() == 'cfg':
                    series_bool = True
                else:
                    series_bool = False
                if self.formalism == 'rann':
                    for file in os.listdir(path):
                        if file.lower().endswith(file_fmt.lower()):
                            temp = load(file, series=series_bool)
                            temp.export(f'{file.split(".")[0]}.dump')
                elif self.formalism == 'mtp':
                    temp_list = []
                    for file in os.listdir(path):
                        if file.lower().endswith(file_fmt.lower()):
                            temp = load(file, series=series_bool)
                            temp_list.append(temp)
                            temp.export(f'{file.split(".")[0]}.cfg')
                elif self.formalism == 'soap':
                    # TODO - ADD IN .xyz SUPPORT?
                    pass
        else:
            if self.formalism == 'soap':
                raise ValueError('Please specify the file format of the atomic structure files you\
                        would like to examine. pyRANN does not currently support loading in .xyz files.')

                    # export = series([j for i in range(len(temp_list)) for j in temp_list[i].systems])
                    # export.export('combined.cfg')

        if self.formalism == 'rann':
            if self.ntypes == 1:
                a = calibration.PairRANN(self.input_file)
                a.setup()
                filenames = np.array([a[i].filename for i in range(a.nsims)
                                      for j in range(a[i].inum)])
                global_sim_num = np.array([i for i in range(a.nsims) for j in range(a[i].inum)])
                local_temp = np.array([j for i in a.sims_per_file for j in range(i)], dtype=np.int64)
                # local_sim_num = np.array([local_temp[i] for i in range(a.nsims) for j in range(a[i].inum)], dtype=np.int64)
                local_sim_num = np.array([a[i].timestep for i in range(a.nsims)
                                          for j in range(a[i].inum)])
                local_id = np.array([a.id(i)[j] for i in range(a.nsims) for j in range(a[i].inum)], dtype=np.int64)
                features = np.array([a.feature(i,j) for i in range(a.nsims) for j in range(a[i].inum)], dtype=np.float64)
                types = np.array([a[i].types[j] for i in range(a.nsims) for j in range(a[i].inum)], dtype=int)

                self.pair_rann = a
            else:
                a = calibration.PairRANN(self.input_file)
                a.setup()
                filenames = np.array([a[i].filename for i in range(a.nsims)
                                      for j in range(a[i].inum)])
                global_sim_num = np.array([i for i in range(a.nsims) for j in range(a[i].inum)])
                local_temp = np.array([j for i in a.sims_per_file for j in range(i)], dtype=np.int64)
                # local_sim_num = np.array([local_temp[i] for i in range(a.nsims) for j in range(a[i].inum)], dtype=np.int64)
                local_sim_num = np.array([a[i].timestep for i in range(a.nsims)
                                          for j in range(a[i].inum)])
                local_id = np.array([a.id(i)[j] for i in range(a.nsims) for j in range(a[i].inum)], dtype=np.int64)
                features_dict = {f'{i}': [] for i in range(1, self.ntypes+1)}
                for k in range(1, self.ntypes+1):
                    features_dict[f'{k}'] = np.array([a.feature(i,j) for i in range(a.nsims) for j in range(a[i].inum) if a[i].types[j] == k-1])
                types = np.array([a[i].types[j] for i in range(a.nsims) for j in range(a[i].inum)], dtype=int)
                self.pair_rann = a
                # print(f'\n\n{features_dict = }\n\n')
                # return None

        elif self.formalism == 'mtp':
            try:
                from . import mtp_bindings
            except ImportError:
                raise ImportError('Please install the additional pyrann_mtp package '
                                  'by one of the following methods: \n'
                                  'pip3 install "pyrann[mtp]"\n'
                                  'pip3 install "pyrann[all]"\n')
            # if not importlib.util.find_spec('pyrann_mtp.mtp_bindings'):
            # if not importlib.util.find_spec('pyrann.mtp_bindings'):
                # raise ImportError('\nPlease compile mtp_bindings shared library file.\n')
            # else:
                # from . import mtp_bindings
            cfgs = []
            filename_list = []
            loaded_cfgs = []
            for file in os.listdir(path):
                if file.lower().endswith('.cfg'):
                    loaded_cfgs.append(load(file, series=True))
                    filename_list.append(file)
                    cfgs.append(mtp_bindings.Configuration(file))
            pot = mtp_bindings.MTP(self.input_file)
            cutoff = pot.cutoff()
            for i in cfgs:
                i.init_nbhs(cutoff)
            if len(cfgs) == 1:
                features = np.array([pot.calc_basis_funcs(k)[1:] 
                                     for i in cfgs 
                                     for j in range(i.ncfg()) 
                                     for k in i.nbhs(j)]) 
                filenames = np.array([filename_list[i] 
                                      for i in range(len(filename_list)) 
                                      for j in range(len(loaded_cfgs[i].systems)) 
                                      for k in range(loaded_cfgs[i].systems[j].natoms)])
                local_sim_num = np.array([j 
                                          for i in range(len(filename_list)) 
                                          for j in range(len(loaded_cfgs[i].systems)) 
                                          for k in range(loaded_cfgs[i].systems[j].natoms)])
                # Working under the assumption that MTP trains over only 1 .cfg file
                global_sim_num = np.array([j 
                                           for i in range(len(filename_list)) 
                                           for j in range(len(loaded_cfgs[i].systems)) 
                                           for k in range(loaded_cfgs[i].systems[j].natoms)])
                local_id = np.array([k 
                                     for i in range(len(filename_list)) 
                                     for j in range(len(loaded_cfgs[i].systems)) 
                                     for k in range(loaded_cfgs[i].systems[j].natoms)])
                types = np.array([k for i in cfgs
                                       for j in i.types
                                       for k in j])
                # print(f'\n\n{types = }\n\n')
            else:
                features = np.array([pot.calc_basis_funcs(k) 
                                     for i in cfgs 
                                     for j in range(i.ncfg()) 
                                     for k in i.nbhs(j)]) 
                filenames = np.array([filename_list[i] 
                                      for i in range(len(filename_list)) 
                                      for j in range(len(loaded_cfgs[i].systems)) 
                                      for k in range(loaded_cfgs[i].systems[j].natoms)])
                local_sim_num = np.array([j 
                                          for i in range(len(filename_list)) 
                                          for j in range(len(loaded_cfgs[i].systems)) 
                                          for k in range(loaded_cfgs[i].systems[j].natoms)])
                types = np.array([k for i in cfgs
                                  for j in i.types
                                  for k in j])
                # print(f'\n\n{types = }\n\n')
                # global_temp = 0
                # TODO - MAKE SURE THIS MATH IS CORRECT
                # global_sim_num = np.array([global_temp:=global_temp*i+(j+i) for i in range(len(filename_list)) for j in range(len(loaded_cfgs[i].systems)) for k in range(loaded_cfgs[i].systems[j].natoms)])
                global_sim_num = []
                global_temp = 0
                for i in range(len(filename_list)):
                    for j in range(len(loaded_cfgs[i].systems)):
                        for k in range(loaded_cfgs[i].systems[j].natoms):
                            global_sim_num.append(global_temp)
                        global_temp += 1
                global_sim_num = np.asarray(global_sim_num)

                local_id = np.array([k 
                                     for i in range(len(filename_list)) 
                                     for j in range(len(loaded_cfgs[i].systems)) 
                                     for k in range(loaded_cfgs[i].systems[j].natoms)])
            features_dict = {f'{i}': features[types==i-1] for i in range(1,self.ntypes+1)}
            print(f'\n\n{features_dict = }\n\n')
        elif self.formalism == 'soap':
            from quippy.descriptors import Descriptor
            import ase
            from ase.io import read
            import xml.etree.ElementTree as ET

            tree = ET.parse(self.input_file)
            root = tree.getroot()

            for elem in root.iter('descriptor'):
                if 'soap' in elem.text:
                    soap = elem.text
            ase_dict = {'dump':  'lammps-dump-text', 'cfg': 'cfg', 
                        'dat': 'lammps-data', 'data': 'lammps-data', 'poscar': 'vasp'}

            loaded_files = []
            filename_list = []
            ase_list = []
            for file in os.listdir(path):
                if file.lower().endswith(f'.{file_fmt}'):
                    loaded_files.append(load(file, series=True))
                    # loaded_cfgs.append(load(file, series=True))
                    filename_list.append(file)
                    # cfgs.append(mtp_bindings.Configuration(file))
                    ase_list.append(read(file, index=':', format=ase_dict[file_fmt]))

            for i in range(len(ase_list)):
                if isinstance(good_arg, str):
                    for j in ase_list[i]:
                        j.symbols[:] = good_arg 
                else:
                    for j in range(len(ase_list[i])):
                        for k in ase_list[i][j].symbols:
                # for j in range(len(ase_list[i])):
                #     for k in ase_list[i][j].symbols:

                            # if loaded_files[i].systems[j].types[k]
                            k = good_arg[int(loaded_files[i].systems[j].types[k]-1)]
            desc = Descriptor(soap)
            # features = np.asarray([desc.calc(k) for i in ase_list for j in i for k in j])
            # features = np.asarray([desc.calc(j)['data'] for i in ase_list for j in i])
            features = desc.calc(ase_list)
            features = np.asarray([k for i in features for j in i for k in j['data']])
            # features = np.asarray([j['data'].reshape(-1, j['data'].shape[-1]) for i in features for j in i])
            # features = features.reshape(-1, features.shape[-1])
            # print(f'\n\n{features.shape = }\n\n')
            # print(f'{features = }\n\n')
            filenames = np.asarray([filename_list[i] 
                                    for i in range(len(filename_list)) 
                                    for j in range(len(loaded_files[i].systems)) 
                                    for k in range(loaded_files[i].systems[j].natoms)])
            # global_sim_num = np.asarray([
            global_sim_num = []
            global_temp = 0
            for i in range(len(filename_list)):
                for j in range(len(loaded_files[i].systems)):
                    for k in range(loaded_files[i].systems[j].natoms):
                        global_sim_num.append(global_temp)
                    global_temp += 1
            global_sim_num = np.asarray(global_sim_num)
            local_sim_num = np.asarray([j 
                                        for i in range(len(filename_list)) 
                                        for j in range(len(loaded_files[i].systems)) 
                                        for k in range(loaded_files[i].systems[j].natoms)])
            local_id = np.asarray([k 
                                   for i in range(len(filename_list)) 
                                   for j in range(len(loaded_files[i].systems)) 
                                   for k in range(loaded_files[i].systems[j].natoms)])

        self.filenames = filenames
        self.global_sim_num = global_sim_num
        self.local_sim_num = local_sim_num
        self.local_id = local_id
        self.types = types

        if standardize and self.ntypes == 1:
            scaler = StandardScaler()
            scaler.fit(features)
            features = scaler.transform(features)
        elif standardize and self.ntypes > 1:
            scaler = StandardScaler()
            for i in range(1, self.ntypes+1):
                scaler.fit(features_dict[f'{i}'])
                features_dict[f'{i}'] = scaler.transform(features_dict[f'{i}'])
            features = features_dict
        self.features = features
        unique_filenames, filenames_index = np.unique(self.filenames, return_index=True)
        filenames_index = np.argsort(filenames_index)
        unique_filenames = unique_filenames[filenames_index]
        structures = [load(i, series=True) for i in unique_filenames]
        structures = series([j for i in structures for j in i.systems])
        self.structures = structures

    def density(self) -> np.ndarray:
        """
        Finds the average feature-space density for each simulation using the 100 nearest neighbors for each atom. 
        Excludes atoms that belong to the same global simulation number.

        Returns
        -------
        np.ndarray
            1-D array (length nsims) of average feature-space density.

        Raises
        ------
        ValueError
            If either features or global_sim_num is not set
        """
        # if self.features == np.zeros((100,100)) or self.global_sim_num == np.zeros(100):
        if not np.any(self.features) or not np.any(self.global_sim_num):
            raise ValueError('Please set features and global_sim_num before calling this function.')

        model = NearestNeighbors(n_neighbors=100, n_jobs=-1)
        model.fit(self.features)
        dd, ii = model.kneighbors(self.features)

        global_unique, global_index = np.unique(self.global_sim_num, return_index=True)
        global_unique = self.global_sim_num[global_index]

        n_points = len(ii)
        k = ii.shape[1]

        neighbor_sims = self.global_sim_num[ii]
        same_sim = (neighbor_sims == self.global_sim_num[:, None])
        valid = (~same_sim)

        has_valid = valid.any(axis=1)

        rows = np.arange(n_points)

        fallback_idx = k-1

        avg_dist = np.where(
                has_valid,
                np.mean(np.ma.masked_array(dd[rows, :], mask=~valid), axis=1),
                1000*dd[rows, fallback_idx]
                )
        dens = 1.0 / avg_dist
        return dens

    def get_cv(self,
               percent: float = 50.0,
               metric: Optional[Callable] = None,
               **kwargs
               ) -> np.ndarray:

        if metric == None:

            # deleted = np.zeros(len(self.global_sim_num))
            model = NearestNeighbors(n_neighbors=100, n_jobs=-1)
            model.fit(self.features)
            dd, ii = model.kneighbors(self.features)

            global_unique, global_index = np.unique(self.global_sim_num, return_index=True)
            global_unique = self.global_sim_num[global_index]
            loop_size = int(len(global_unique)*(percent/100))

            deleted = np.zeros(len(global_unique))

            n_points = len(ii)
            k = ii.shape[1]

            q25 = np.percentile(dd, 25, axis=1, keepdims=True)
            q75 = np.percentile(dd, 75, axis=1, keepdims=True)
            iqr = q75 - q25
            threshold = q75 + 1.5*iqr
            masked_array = np.ma.masked_greater_equal(dd, threshold)

            # for i in range(loop_size):
            neighbor_sims = self.global_sim_num[ii]

            same_sim = (neighbor_sims == self.global_sim_num[:, None])
            nbr_deleted = deleted[neighbor_sims]


            valid = (~same_sim) & (nbr_deleted == 0)
            has_valid = (valid.any(axis=1)) & (masked_array.any(axis=1))
            rows = np.arange(n_points)
            fallback_idx = k-1
            # masked_array = np.ma.masked_array(masked_array[rows, :], mask=~valid)
            # masked_array |= (~valid)
            masked_array = np.ma.masked_where(~valid, masked_array)
            # avg_dist = np.where(
            #         has_valid,
            #         np.mean(np.ma.masked_array(dd[rows, :], mask=~valid), axis=1),
            #         1000*dd[rows, fallback_idx]
            #         )
            # avg_dist = np.where(
            #         has_valid,
            #         np.mean(masked_array, axis=1),
            #         1000*dd[rows, fallback_idx]
            #         )
            # dens = 1.0 / avg_dist
            avg_dist = np.where(
                    has_valid,
                    np.mean(masked_array, axis=1),
                    -1
                    )
            avg_dist = np.ma.masked_where(avg_dist == -1, avg_dist)
            # dens = 1.0 / avg_dist
            avg_dens = 1.0 / avg_dist
            count = np.bincount(self.global_sim_num)
            sum_x = np.bincount(self.global_sim_num, weights=avg_dens)
            sum_x2 = np.bincount(self.global_sim_num, weights=avg_dens**2)
            mean = sum_x / count
            std = np.sqrt(sum_x2 / count - mean**2)
            # dens = np.array([np.mean(dens[self.global_sim_num==i]) for i in global_unique])
            # std = np.array([np.std(avg_dens[self.global_sim_num==i]) for i in global_unique])
            cv = std / mean
            # print(f'\n\n{cv = }\n\n')
            metric = np.where(deleted[global_unique] == 0,
                              cv[global_unique],
                              1.0e8)
            # del_pos = int(np.argmax(metric))
            del_pos = int(np.argmin(metric))
            del_sim_num = int(global_unique[del_pos])

            deleted = np.where(
                    (global_unique != del_sim_num) & (deleted[global_unique] != 1),
                    0, 1
                    ).astype(np.float64)

            keep = np.array([global_unique[i] for i in range(len(deleted)) if deleted[i] == 0])
        else:
            keep = metric(**kwargs)
        # return keep
        return cv

    def reduce(self,
               percent: float = 50.0,
               metric: Optional[Union[Callable, None]] = None,
               **kwargs
               ) -> np.ndarray:
        """
        Reduces the database by ${percent}%. 
        The default metric is to delete simulations in the most dense regions of the fingerprint space.

        Parameters
        ----------
        percent
            The percentage of data to delete.
        metric
            If given, this must be a user defined function that takes
            in values and deletes a certain amount of data.
        **kwargs
            Any additional arguments that the user defined function
            needs.

        Returns
        -------
        np.ndarray
            1-D array of global simulation numbers to keep in the database.
        """
        # loop_size = int(len(self.global_sim_num)*(percent/100))
        # print(f'{loop_size = }')

        if metric == None:
            # min_cv = []
            # median_cv = []
            # mean_cv = []
            min_threshold = 1.0

            # deleted = np.zeros(len(self.global_sim_num))
            if self.ntypes == 1:
                model = NearestNeighbors(n_neighbors=100, n_jobs=-1)
                model.fit(self.features)
                dd, ii = model.kneighbors(self.features)
            else:
                # Neighbors are searched within each element type. kneighbors returns
                # indices into that type's subset, so map them back to global atom
                # indices and store each row at its atom's global position.
                n_atoms = len(self.global_sim_num)
                dd = np.empty((n_atoms, 100))
                ii = np.empty((n_atoms, 100), dtype=int)
                model = NearestNeighbors(n_neighbors=100, n_jobs=-1)
                for i in range(1, self.ntypes+1):
                    type_idx = np.flatnonzero(self.types == i-1)
                    if isinstance(self.features, dict):
                        type_features = self.features[f'{i}']
                    else:
                        type_features = self.features[type_idx]
                    model.fit(type_features)
                    dd_type, ii_type = model.kneighbors(type_features)
                    dd[type_idx] = dd_type
                    ii[type_idx] = type_idx[ii_type]

            global_unique, global_index = np.unique(self.global_sim_num, return_index=True)
            global_unique = self.global_sim_num[global_index]
            loop_size = int(len(global_unique)*(percent/100))

            save_dd = dd

            deleted = np.zeros(len(global_unique))

            n_points = len(ii)
            k = ii.shape[1]

            q25 = np.percentile(dd, 25, axis=1, keepdims=True)
            q75 = np.percentile(dd, 75, axis=1, keepdims=True)
            iqr = q75 - q25
            threshold = q75 + 1.5*iqr
            mask = np.ma.getmaskarray(np.ma.masked_greater_equal(dd, threshold))

            neighbor_sims = self.global_sim_num[ii]
            same_sim = (neighbor_sims == self.global_sim_num[:,None])
            valid = ~same_sim

            # Deleting a simulation only changes the rows that have it as a neighbor,
            # so per-row densities are cached and only those rows are recomputed.
            # Inverted index: sim number -> flat positions in neighbor_sims.
            flat_order = np.argsort(neighbor_sims.ravel(), kind='stable')
            flat_sorted = neighbor_sims.ravel()[flat_order]
            row_of = flat_order // k
            all_rows = np.arange(n_points)
            avg_dens = np.empty(n_points)
            std_dens = np.empty(n_points)
            count = np.bincount(self.global_sim_num)

            del_sim_num = None
            # has_valid uses the previous iteration's mask, so rows changed last
            # iteration must be recomputed again this iteration.
            prev_rows = all_rows
            while min_threshold > 1e-3:
                if del_sim_num is None:
                    cur_rows = all_rows
                else:
                    lo, hi = np.searchsorted(flat_sorted, [del_sim_num, del_sim_num+1])
                    valid.ravel()[flat_order[lo:hi]] = False
                    cur_rows = np.unique(row_of[lo:hi])
                rows = np.union1d(cur_rows, prev_rows)
                prev_rows = cur_rows

                valid_rows = valid[rows]
                prev_masked = np.ma.MaskedArray(dd[rows], mask=mask[rows])
                mask[rows] |= ~valid_rows
                masked_array = np.ma.MaskedArray(dd[rows], mask=mask[rows])
                has_valid = (valid_rows.any(axis=1)) & (prev_masked.any(axis=1))
                avg_dist = np.where(
                        has_valid,
                        np.mean(masked_array, axis=1),
                        -1
                        )
                std_dist = np.where(
                        has_valid,
                        np.std(1/masked_array, axis=1),
                        1.0e12
                        )
                avg_dist = np.ma.masked_where(avg_dist == -1, avg_dist)
                # bincount only sees the underlying data of the masked arrays
                avg_dens[rows] = np.ma.getdata(1.0 / avg_dist)
                std_dens[rows] = np.ma.getdata(np.ma.masked_where(std_dist == 1.0e12, std_dist))
                sum_x = np.bincount(self.global_sim_num, weights=avg_dens)
                mean = sum_x / count
                sum_std = np.bincount(self.global_sim_num, weights=std_dens)
                std = sum_std / count
                cv = std / mean
                if min_threshold <= 1.0e-3:
                    break
                # min_cv.append(min(cv))
                # median_cv.append(np.median(cv))
                # mean_cv.append(np.mean(cv))
                metric = np.where(deleted[global_unique] == 0,
                                  cv[global_unique],
                                  1.0e8)
                del_pos = int(np.argmin(metric))
                # Every remaining sim has cv >= 1e8 (or none remain), so argmin picked an
                # already deleted sim; nothing can change from here and the loop would never end.
                if deleted[global_unique][del_pos] != 0:
                    break
                del_sim_num = int(global_unique[del_pos])

                deleted = np.where(
                        (global_unique != del_sim_num) & (deleted[global_unique] != 1),
                        0, 1
                        ).astype(np.float64)
                min_threshold = min(cv)
            # keep = np.array([global_unique[i] for i in range(len(deleted)) if deleted[i] == 0])
            keep = global_unique[deleted==0]
        else:
            keep = metric(**kwargs)
        # min_cv = np.asarray(min_cv)
        # median_cv = np.asarray(median_cv)
        # mean_cv = np.asarray(mean_cv)
        # return keep, min_cv, median_cv, mean_cv
        return keep

    def get_umap(self, all=False, **kwargs):
        """
        Initializes UMAP for the set features.

        Parameters
        ----------
        **kwargs
            Any UMAP arguments. pyRANN defaults use UMAP defaults
            except for the following: verbose=True, init="pca", n_neighbors=54.
            If kwargs are defined, all undefined UMAP args will default back
            to UMAP default.

        Returns
        -------
        An instance of UMAP to visualize the descriptor space

        Raises
        ------
        ValueError
            If the features are not set

        Notes
        -----
        Uniform Manifold Approximation and Projection for Dimension Reduction (UMAP) [1]_.
        Please see https://umap-learn.readthedocs.io/en/latest/

        References
        ----------
        .. [1] McInnes, L, Healy, J, UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction, ArXiv e-prints 1802.03426, 2018
        """
        import umap
        # import umap.plot
        # if self.features == np.zeros((100,100)):
        if not np.any(self.features):
            raise ValueError('Please set the features before calling this function.')

        if self.ntypes == 1:
            if not kwargs:
                mapper = umap.UMAP(verbose=True, init='pca', n_neighbors=54).fit(self.features)
            else:
                mapper = umap.UMAP(**kwargs).fit(self.features)
            return mapper
        else:
            if not all:
                mapper_list = []
                for i in range(1,self.ntypes+1):
                    if not kwargs:
                        # mapper = umap.UMAP(verbose=True, init='pca', n_neighbors=54).fit(self.features[self.types==i])
                        mapper = umap.UMAP(verbose=True, init='pca', n_neighbors=54).fit(self.features[f'{i}'])
                    else:
                        # mapper = umap.UMAP(**kwargs).fit(self.features[self.types==i])
                        mapper = umap.UMAP(**kwargs).fit(self.features[f'{i}'])
                    mapper_list.append(mapper)
                return mapper_list
            else:
                global_list = []
                local_list = []
                all_features = np.array([j for i in self.features for j in self.features[f'{i}']])
                for i in range(1, self.ntypes+1):
                    global_temp = self.global_sim_num[self.types==i-1]
                    global_list.append(global_temp)
                    local_id_temp = self.local_id[self.types==i-1]
                    local_list.append(local_id_temp)
                    # id_temp = self.local

                local_array = np.array([j for i in local_list for j in i])
                global_array = np.array([j for i in global_list for j in i])
                sort_array = np.array([[global_array[i], local_array[i]] for i in range(len(global_array))])
                sort_index = np.lexsort((sort_array[:,1], sort_array[:,0]))
                all_features = all_features[sort_index]

                if not kwargs:
                    mapper = umap.UMAP(verbose=True, init='pca', n_neighbors=54).fit(all_features)
                else:
                    mapper = umap.UMAP(**kwargs).fit(all_features)
                return mapper


    def plot(self,
             mapper,
             color_data: npt.ArrayLike,
             hover_info: dict,
             color_type: Optional[str] = 'categorical',
             rescale_colorbar: Optional[bool] = False,
             cmap: Optional[str] = 'Viridis256',
             subset_points: Optional[Union[npt.ArrayLike, None]] = None,
             key_str: Optional[Union[str, None]] = None):
        """
        Saves an interactive bokeh html plot to visualize the feature-space.

        Parameters
        ----------
        mapper
            UMAP instance
        color_data
            The data that determines how each data point in the interactive plot is colored. 
        hover_info
            Dictionary containing the information that will appear when a
            data point is hovered over in the interactive plot. The key will be
            the label and the values should be arrays of length natoms.
        color_type
            Type of coloring to use. If categorical, each unique item
            in color_data gets its own color. If linear, viridis colormap will be
            used to color the data from min(color_data) to max(color_data).
            Defaults to categorical.
        rescale_colorbar
            Boolean to rescale colorbar when changing the visible
            range on the plot if color_type == 'linear'. Ignored if
            color_type == 'categorical'.
        cmap
            String representation of desiried 256 color palette from Bokeh.
        subset_points
            1-D array of booleans of length natoms. True means that 
            the data point for that atom should be plotted.
        key_str
            The string to name the html file.

        Notes
        -----
        Todo
            * Change method to where rescale_colorbar, cmap are kwargs.
            * Add in kwargs for plot size and background fill color. 
        """
        hover_data = pd.DataFrame(hover_info)
        data = pd.DataFrame(mapper.embedding_, columns=('x', 'y'))
        tooltip_dict = {}
        for col_name in hover_data:
            data[col_name] = hover_data[col_name]
            tooltip_dict[col_name] = '@{'+col_name+'}'
        tooltips = list(tooltip_dict.items())
        if color_type.lower() == 'categorical':
            if len(data['x']) > 8000:
                radius = 1
            else:
                radius = 2
            unique, index = np.unique(color_data, return_index=True)
            index = np.argsort(index)
            unique = unique[index]
            color_key = [plc.to_hex(c) 
                         for c in 
                         plt.get_cmap('cet_glasbey_category10')(np.linspace(0,1,np.unique(color_data).shape[0]))]
            new_color = dict(zip(unique, color_key))
            data['label'] = color_data
            data['color'] = pd.Series(color_data).map(new_color)

            if subset_points is not None:
                data['subset'] = subset_points
                data = data[data['subset']==True]
                data = data.drop('subset', axis=1)
                data = data.reset_index(drop=True)

            dfs = [data[data['label']==i] for i in unique]
            fig = bpl.figure(width=1900, height=1000, tooltips=tooltips,
                             tools=('pan,wheel_zoom,box_zoom,save,reset,help'),
                             background_fill_color='black')
            for i in range(len(dfs)):
                data_source = bpl.ColumnDataSource(dfs[i])
                fig.circle(x='x', y='y', source=data_source, color='color', radius=radius,
                           radius_units='screen', legend_label=unique[i])
            fig.legend.location = 'top_left'
            fig.legend.click_policy = 'hide'
            fig.grid.visible=False
            fig.axis.visible=False
            if key_str:
                if key_str.endswith('.html'):
                    key_str = key_str.split('.')[0]
                bpl.output_file(filename=f'{key_str}.html')
            bpl.save(fig)
            # bpl.show(fig)
            # if key_str:
            #     py_file = os.path.basename(__file__)
            #     base_file = py_file.split('.')[0]
            #     os.system(f'mv {base_file}.html {key_str}.html')

        elif color_type.lower() == 'linear':
            cmaps = ['Greys256', 'Inferno256', 'Magma256', 'Plasma256',
                     'Viridis256', 'Cividis256', 'Turbo256']
            if cmap in cmaps:
                palettes = importlib.import_module('bokeh.palettes')
                cmap = getattr(palettes, f'{cmap}')
            else:
                raise ImportError(f'Please choose a bokeh palette from the following:\n{cmaps}')
            if len(data['x']) >= 8000:
                radius = 1
            else:
                radius = 2

            data['color'] = color_data
            if subset_points is not None:
                data['subset'] = subset_points
                data = data[data['subset']==True]
                data = data.drop('subset', axis=1)
                data = data.reset_index(drop=True)
            data_source = bpl.ColumnDataSource(data)
            visible = bpl.ColumnDataSource(data)
            color_mapper = LinearColorMapper(palette=cmap,
                                             low=min(color_data),
                                             high=max(color_data))
            fig = bpl.figure(width=1900, height=1000, tooltips=tooltips,
                             tools=('pan,wheel_zoom, box_zoom,save,reset,help'),
                             background_fill_color='black')
            fig.circle(x='x', y='y', source=visible,
                       color=transform('color', color_mapper),
                       radius=radius,
                       radius_units='screen')
                       # fill_alpha=0.5,
                       # line_alpha=0.1,
                       # hatch_alpha=0.1)
            color_bar = ColorBar(color_mapper=color_mapper, label_standoff=12)
            fig.add_layout(color_bar, 'left')
            if key_str:
                if key_str.endswith('.html'):
                    key_str = key_str.split('.')[0]
                bpl.output_file(filename=f'{key_str}.html')
            fig.grid.visible=False
            fig.axis.visible=False

            slider = RangeSlider(
                    start=min(color_data),
                    end=max(color_data),
                    value=(min(color_data), max(color_data)),
                    step=(max(color_data)-min(color_data))/200,
                    title='Value Range',
                    width=650,
                    )
            if rescale_colorbar:
                callback = CustomJS(
                        args=dict(source=data_source,
                                  visible=visible,
                                  slider=slider,
                                  color_mapper=color_mapper),
                        code="""
                        const low = slider.value[0];
                        const high = slider.value[1];

                        const src = source.data;
                        const n = src['color'].length;

                        const filtered = {};

                        for (const key in src) {
                            filtered[key] = [];
                        }

                        for (let i = 0; i < n; i++) {
                            if (src['color'][i] >= low && src['color'][i] <= high) {
                                for (const key in src) {
                                    filtered[key].push(src[key][i]);
                                }
                            }
                        }

                        visible.data = filtered;

                        color_mapper.low = low;
                        color_mapper.high = high;

                        visible.change.emit();
                        color_mapper.change.emit();
                    """,
                    )
                # callback = CustomJS(
                #         args=dict(source=data_source,
                #                   visible=visible,
                #                   slider=slider,
                #                   color_mapper=color_mapper),
                #         code="""
                #         const low = slider.value[0];
                #         const high = slider.value[1];

                #         const src_x = source.data['x'];
                #         const src_y = source.data['y'];
                #         const src_val = source.data['color'];

                #         const new_x = [];
                #         const new_y = [];
                #         const new_val = [];

                #         for (let i =0; i < src_val.length; i++) {
                #             if (src_val[i] >= low && src_val[i] <= high) {
                #                 new_x.push(src_x[i]);
                #                 new_y.push(src_y[i]);
                #                 new_val.push(src_val[i]);
                #             }
                #         }

                #         visible.data = { x: new_x, y: new_y, color: new_val };

                #         color_mapper.low = low;
                #         color_mapper.high = high;

                #         visible.change.emit();
                #         color_mapper.change.emit();
                #     """,
                #     )
            else:
                callback = CustomJS(
                        args=dict(source=data_source,
                                  visible=visible,
                                  slider=slider,
                                  color_mapper=color_mapper),
                        code="""
                        const low = slider.value[0];
                        const high = slider.value[1];

                        const src = source.data;
                        const n = src['color'].length;

                        const filtered = {};

                        for (const key in src) {
                            filtered[key] = [];
                        }

                        for (let i = 0; i < n; i++) {
                            if (src['color'][i] >= low && src['color'][i] <= high) {
                                for (const key in src) {
                                    filtered[key].push(src[key][i]);
                                }
                            }
                        }

                        visible.data = filtered;

                        visible.change.emit();
                    """,
                    )
            slider.js_on_change("value", callback)
            layout = column(fig, slider)

            bpl.save(layout)
        else:
            raise ValueError('color_type must either be "categorical" or "linear"')

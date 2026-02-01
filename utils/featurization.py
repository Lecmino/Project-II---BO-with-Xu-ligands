import re
import morfeus
import numpy as np
import traceback
import pandas as pd
from joblib import Parallel, delayed
import os
from tqdm.notebook import tqdm

#%%%%%%%%%%%%%%%%%%%%%%%%  Solving the ligand structure   %%%%%%%%%%%%%%%%%%%%%%%%

def get_index(elements, coordinates):
    """
    Prerequist: 
    Single Pd, P, S
    Single Csp2 bound to P

    If has sulfure:
        Sulfonamide
        Same enantiomere (CH) for all ligands

    return: Pd_index, P_index, Csp2_index, S_index, N_index, O_index, CH_index, C_sub, N_sub

    where: CH_index is the index of the chiral carbon bearing substituent, C_sub the first carbon of the substituant and N_sub the first carbon of the N substituant.
    """

    Pd_indices = np.where(elements=='Pd')[0]
    if len(Pd_indices)>1:
        raise Exception('More than one Pd.')
    
    P_indices = np.where(elements=='P')[0]
    if len(P_indices)>1:
        raise Exception('More than one P.')

    Pd_index=Pd_indices[0]
    P_index=P_indices[0]

    connectivity_matrix=morfeus.utils.get_connectivity_matrix(coordinates, elements)
    connected_to_P=np.where(connectivity_matrix[P_index] == 1)[0]
    
    #find the sp2 carbon connected to the phosphine
    Csp2_index = None

    for idx in connected_to_P:
        if elements[idx]=='C':
            connections = np.where(connectivity_matrix[idx] == 1)[0]
            n_conn = len(connections)
            n_conn = n_conn -1 if Pd_index in connections else n_conn

            if n_conn == 3:
                if Csp2_index != None:
                    raise Exception('Could not identify single Csp2 connected to phosphine.')
                Csp2_index = idx


    S_indices = np.where(elements=='S')[0]

    S_index, N_index, O_index, CH_index, C_sub, N_sub = (None, None, None, None, None, None)

    if len(S_indices)==1:

        S_index = S_indices[0]
        connected_to_S=np.where(connectivity_matrix[S_index] == 1)[0]

        #find N and O atom of sulfinamide

        for idx in connected_to_S:
            if elements[idx]=='N':
                N_index = idx
            if elements[idx]=='O':
                O_index = idx

        #find carbon bearing substituants
        H_index = None

        connected_C = None

        connected_to_N=np.where(connectivity_matrix[N_index] == 1)[0]
        for idx in connected_to_N:
            if elements[idx]=='C':
                connections = np.where(connectivity_matrix[idx] == 1)[0]
                connections = connections[connections != N_index]
                
                connected_H = connections[elements[connections]=='H']

                if (len(connected_H) == 1): 
                    temp_CH_idx = idx
                    H_index = connected_H[0]

                    #discriminate from Csp2
                    CH_connections = np.where(connectivity_matrix[temp_CH_idx] == 1)[0]

                    connected_C = CH_connections[elements[CH_connections]=='C']

                    if len(connected_C) == 2:
                        if CH_index is not None:
                            raise Exception('More than 1 CH were identified.')
                        CH_index = idx

        #find first carbon of substituant

        v1 = coordinates[N_index]-coordinates[CH_index]
        v2 = coordinates[H_index]-coordinates[CH_index]

        C3 = connected_C[0]
        C4 = connected_C[1]

        v3 = coordinates[C3]-coordinates[CH_index]
        v4 = coordinates[C4]-coordinates[CH_index]

        p = np.cross(v1, v2)

        if np.dot(p, v3) < 0:
            C_sub = C3

        else:
            C_sub = C4

        if np.dot(p, v3)*np.dot(p, v4)>0:
            raise Exception('Chiral center undetermined.')
        
        #N substituent
        N_temp = list(set(connected_to_N).difference(set([S_index, CH_index])))
        if len(N_temp) > 1:
            raise Exception('Could not identify Nsub')
        
        N_sub = N_temp[0]

    return Pd_index, P_index, Csp2_index, S_index, N_index, O_index, CH_index, C_sub, N_sub

#%%%%%%%%%%%%%%%%%%%%%%%%  XTB descriptors   %%%%%%%%%%%%%%%%%%%%%%%%

def xtb_descriptors(xyz_file, log_file):
    all_features = {}
    features_name = {}

    try:
        #electronics
        electronic_features = {}

        with open(log_file, 'r') as f:
            log = f.read()
            f.close()

        electronic_features['HOMO'] = float(re.search(r'\d\s*(-\d.\d*) \(HOMO\)', log).group(1))
        electronic_features['LUMO'] = float(re.search(r'\d\s*(-\d.\d*) \(LUMO\)', log).group(1))
        electronic_features['LUMO-HOMO'] = float(re.search(r'HOMO-LUMO GAP\s*(\d.\d*) eV', log).group(1))
        electronic_features['E_tot'] = float(re.search(r'\sTOTAL ENERGY\s*(-\d*.\d*) Eh', log).group(1))
        electronic_features['dipole'] = float(re.search(r'molecular dipole:\n\s.*\n.*\n.*\s(\d.\d*)', log).group(1))
        electronic_features['fermi'] = float(re.search(r'Fermi-level\s*-\d*.\d* Eh\s*(-\d.*\d*) eV', log).group(1))

        #sterics
        steric_features = steric_descriptors(xyz_file)

        #topological
        topological_features = {}
        topological_features['covCN-Pd'] = float(re.search(r'covCN(.|\n)*Pd\s*(\d.\d*)\s*-\d.', log).group(2))

        
        all_features.update(electronic_features)
        all_features.update(steric_features)
        all_features.update(topological_features)

        features_name = {'electronic':list(electronic_features.keys()),
                        'steric':list(steric_features.keys()),
                        'topological': list(topological_features.keys()),
                        'all':list(all_features.keys())}
    except Exception as err:
        with open('xtb_featurization.log', 'a') as f:
            f.write('error')
            f.write(xyz_file)
        print(err)
    
    return all_features, features_name

#%%%%%%%%%%%%%%%%%%%%%%%%  Steric descriptors   %%%%%%%%%%%%%%%%%%%%%%%%

def steric_descriptors(elements, coordinates, indices):
    
    Pd_index, P_index, Csp2_index, S_index, N_index, O_index, CH_index, C_sub, N_sub = indices

    ca = morfeus.ConeAngle(elements, coordinates, Pd_index+1)

    sasa_ = morfeus.SASA(elements, coordinates)
    solid_angle_ = morfeus.SolidAngle(elements, coordinates, Pd_index+1) #careful, Morfeus uses indices starting from onem however.      

    bv_3_5 = morfeus.BuriedVolume(elements, coordinates, Pd_index+1, radius=3.5, z_axis_atoms=[P_index+1], xz_plane_atoms=[Csp2_index+1])
    bv_5 = morfeus.BuriedVolume(elements, coordinates, Pd_index+1, radius=5, z_axis_atoms=[P_index+1], xz_plane_atoms=[Csp2_index+1])

    bv_3_5.octant_analysis()
    bv_3_5.compute_distal_volume(method="buried_volume", octants=True)

    bv_5.octant_analysis()
    bv_5.compute_distal_volume(method="buried_volume", octants=True)

    sterimol=morfeus.Sterimol(elements, coordinates, Pd_index+1, P_index+1)
    

    steric_features = {
        "cone_angle": ca.cone_angle,

        "sasa":sasa_.area,
        "sasa_V_inside":sasa_.volume,
        
        "solid_angle":solid_angle_.solid_angle,
        "solid_cone_angle":solid_angle_.cone_angle,
        "solid_angle_G":solid_angle_.G,

        "L(Pd-P)":sterimol.L_value,
        "B1(Pd-P)":sterimol.B_1_value,
        "B5(Pd-P)":sterimol.B_5_value,

        "bv_3_5_frac":bv_3_5.fraction_buried_volume,
        "bv_3_5_distal":bv_3_5.distal_volume,
        "bv_3_5_molecular":bv_3_5.molecular_volume,
       
        "bv_5_frac":bv_5.fraction_buried_volume,
        "bv_5_distal":bv_5.distal_volume,
    }

    if S_index is not None:

        sterimol_Nsub=morfeus.Sterimol(elements, coordinates, N_index+1, N_sub+1)
        sterimol_Csub=morfeus.Sterimol(elements, coordinates, CH_index+1, C_sub+1)

        steric_features["L_Nsub"]=sterimol_Nsub.L_value
        steric_features["B1_Nsub"]=sterimol_Nsub.B_1_value
        steric_features["B5_Nsub"]=sterimol_Nsub.B_5_value

        steric_features["L_Csub"]=sterimol_Csub.L_value
        steric_features["B1_Csub"]=sterimol_Csub.B_1_value
        steric_features["B5_Csub"]=sterimol_Csub.B_5_value


    for i in range(8):
        steric_features[f"bv_3_5_frac_oct_{i}"]=bv_3_5.octants["percent_buried_volume"][i]
        steric_features[f"bv_3_5_distal_oct_{i}"]=bv_3_5.octants["distal_volume"][i]
        steric_features[f"bv_3_5_molecular_oct_{i}"]=bv_3_5.octants["molecular_volume"][i]
    
    for i in range(8):
        steric_features[f"bv_5_frac_oct_{i}"]=bv_5.octants["percent_buried_volume"][i]
        steric_features[f"bv_5_distal_oct_{i}"]=bv_5.octants["distal_volume"][i]

    return steric_features

#%%%%%%%%%%%%%%%%%%%%%%%%  Electronic descriptors   %%%%%%%%%%%%%%%%%%%%%%%%

def electronic_descriptors(log_file, oriented=False):
    electronic_features = {}


    try:
        with open(log_file, 'r') as f:
            log = f.read()
            f.close()
    except:
        print(f'{log_file} does not exist.')
        return {}

    try:
        s = log.split('Single point energy', maxsplit=1)

        opt_log = s[0]
        sp_log = s[1]


        #Natural occupency (iid of orientation)

        for el in ['Pd', 'P', 'S']:
            try:
                exp = r'Summary of Natural Population Analysis:.*'+el+r'\s*\d*\s*(-?\d*\.\d*)\s*\d*\.\d*\s*(\d*\.\d*).*Natural Population'
                s = re.search(exp, sp_log, flags=re.DOTALL)
                #charge = float(s.group(1)) #the charge is just the valence - theo. valence
                val = float(s.group(2))

                electronic_features[f'nao_occ_{el}_val'] = val
                #electronic_features[f'nao_charge_{el}'] = charge
            except:
                print(f'{log_file}: could not compute descriptors associated to element {el}.')    



        #Phosphine natural atomic valence occupency/energy
        nao_P_3s = re.search(r'\d*\s*P\s*\d*\s*S\s*Val\( 3S\)\s*(\d*.\d*)\s*((-\d|\d).\d*)', sp_log)
        nao_occ_P_3s = nao_P_3s.group(1)
        nao_energy_P_3s = nao_P_3s.group(2)

        electronic_features["nao_occ_P_3s"] = float(nao_occ_P_3s)
        electronic_features["nao_energy_P_3s"] = float(nao_energy_P_3s)
    
        nao_tot_occ_P_p=0
        for l in ['x', 'y', 'z']:
            exp = r"\d*\s*P\s*\d*\s*p"+l+"\s*Val\( 3p\)\s*(\d*.\d*)\s*((-\d|\d).\d*)"

            nao_P = re.search(exp, sp_log)
            nao_occ_P = nao_P.group(1)
            nao_energy_P = nao_P.group(2)

            nao_tot_occ_P_p+=float(nao_occ_P)

            if oriented:
                electronic_features["nao_occ_P_3p"+l]=float(nao_occ_P)
                electronic_features["nao_energy_P_3p"+l]=float(nao_energy_P)

        electronic_features["nao_tot_occ_P_p"]=nao_tot_occ_P_p

        #Palladium natural atomic valence occupency/energy
        nao_tot_occ_Pd_d=0
        for l in ['dxy', 'dxz', 'dyz', 'dx2y2', 'dz2']:
            exp=r"\d*\s*Pd\s*\d*\s*"+l+"\s*Val\( 4d\)\s*(\d*.\d*)\s*((-\d|\d).\d*)"

            nao_Pd = re.search(exp, sp_log)
            nao_occ_Pd = nao_Pd.group(1)
            nao_energy_Pd = nao_Pd.group(2)

            nao_tot_occ_Pd_d+=float(nao_occ_Pd)

            if oriented:
                electronic_features["nao_occ_Pd_4"+l]=float(nao_occ_Pd)
                electronic_features["nao_energy_Pd_4"+l]=float(nao_energy_Pd)

        electronic_features["nao_tot_occ_Pd_d"] = nao_tot_occ_Pd_d

        #Phosphine/Sulfur lone pair

        for el in ['S', 'P']:

            try:
                exp = r'\(Occupancy\)\s*Bond\s*orbital\/\s*Coefficients\/\s*Hybrids.*\d*\.\s*\((\d\.\d*)\)\s*LP\s*\(\s*\d*\)\s*'+el+r'\s*\d*\s*s\(\s*(\d*\.\d*)%\)p\s*(\d*\.\d*)\(\s*(\d*\.\d*)%\)d\s*(\d*\.\d*)\(\s*(\d*\.\d*)%\)\n\s*f\s*(\d*\.\d*)\(\s*(\d*\.\d*)%\)'
                s = re.search(exp, sp_log, flags=re.DOTALL)

                electronic_features[f'LP_occ_{el}'] = float(s.group(1))
                electronic_features[f'LP_s_carac_{el}'] = float(s.group(2))
                electronic_features[f'LP_p_coef_{el}'] = float(s.group(3))
                electronic_features[f'LP_p_carac_{el}'] = float(s.group(4))
                electronic_features[f'LP_d_coef_{el}'] = float(s.group(5))
                electronic_features[f'LP_d_carac_{el}'] = float(s.group(6))
                electronic_features[f'LP_f_coef_{el}'] = float(s.group(7))
                electronic_features[f'LP_f_carac_{el}'] = float(s.group(8))

            except:
                print(f'{log_file}: could not compute descriptors associated to element {el}.')   


        #HOMO, LUMO
        homo = re.findall(r"\s*Alpha\s*occ.\s*eigenvalues.*(-\d.\d*)", sp_log)[-1]
        lumo = re.search(r"\s*Alpha\s*virt.\s*eigenvalues --\s*(-\d.\d*)", sp_log).group(1)

        electronic_features['homo'] = float(homo)
        electronic_features['lumo'] = float(lumo)

        #Molecule thermal energy
        dG_thermal = re.search(r"Thermal correction to Gibbs Free Energy=\s*(\d.\d*)", opt_log) #Ha
        dG_thermal = float(dG_thermal.group(1))

        electronic_features["dG_thermal"]=dG_thermal

        #Electronic energy
        E_el = re.search(r" SCF Done:\s*E\(.*PBE1PBE\)\s*=\s*(-*\d*.\d*)", sp_log) #A.U.
        E_el = float(E_el.group(1))
        electronic_features["E_el"]= E_el

        #Molecule free energy
        dG_corr = dG_thermal + E_el
        electronic_features["dG_corr"]= dG_corr

        #Dipole moment
        dipole = re.findall(r"Dipole moment.*\n.*Tot=\s*(\d*.\d*)", sp_log)[-1]
        electronic_features['dipole'] = float(dipole)

    except Exception as e:
        print(f'{log_file} is likely not finished. Exception: {traceback.format_exc()}')
        return {}

    return electronic_features

#%%%%%%%%%%%%%%%%%%%%%%%%  Chemical shifts   %%%%%%%%%%%%%%%%%%%%%%%%

def nics_descriptors(log_file, oriented=False, has_S=True):

    nics_features = {}

    try:
        with open(log_file, 'r') as f:
            log = f.read()
            f.close()

    except:
        print(f'{log_file} does not exist.')
        return nics_features
    

    try:
        cs = re.findall(r"\sH\s*Isotropic =\s*(-?\d*\.\d*)\s*Anisotropy =\s*(\d*\.\d*)\n\s*XX=\s*(-?\d*\.\d*)\s*YX=\s*(-?\d*\.\d*)\s*ZX=\s*(-?\d*\.\d*)\n\s*XY=\s*(-?\d*\.\d*)\s*YY=\s*(-?\d*\.\d*)\s*ZY=\s*(-?\d*\.\d*)\s*XZ=\s*(-?\d*\.\d*)\s*YZ=\s*(-?\d*\.\d*)\s*ZZ=\s*(-?\d*\.\d*)\s*Eigenvalues:\s*(-?\d*\.\d*)\s*(-?\d*\.\d*)\s*(-?\d*\.\d*)", log, flags=re.DOTALL)
        H_nics = cs[-1]
        nics_features['nics_iso']=float(H_nics[0])

        if oriented:
            nics_features['nics_aniso']=float(H_nics[1])

        for el in ['P', 'Pd', 'S']:
            try:
                cs = re.search(r"\s"+el+"\s*Isotropic =\s*(-?\d*\.\d*)\s*Anisotropy =\s*(\d*\.\d*)\n\s*XX=\s*(-?\d*\.\d*)\s*YX=\s*(-?\d*\.\d*)\s*ZX=\s*(-?\d*\.\d*)\n\s*XY=\s*(-?\d*\.\d*)\s*YY=\s*(-?\d*\.\d*)\s*ZY=\s*(-?\d*\.\d*)\s*XZ=\s*(-?\d*\.\d*)\s*YZ=\s*(-?\d*\.\d*)\s*ZZ=\s*(-?\d*\.\d*)\s*Eigenvalues:\s*(-?\d*\.\d*)\s*(-?\d*\.\d*)\s*(-?\d*\.\d*)", log, flags=re.DOTALL)
                nics_features[f'{el}_iso']=float(cs.group(1))
                if oriented:
                    nics_features[f'{el}_aniso']=float(cs.group(2))

            except:
                print(f'{log_file}: Could not get chemical shift for element {el}')

        return nics_features
    except:
        print(f'{log_file} is likely not finished.', traceback.format_exc())
        return nics_features

#%%%%%%%%%%%%%%%%%%%%%%%%  Geometric descriptors   %%%%%%%%%%%%%%%%%%%%%%%%

def geometric_descriptors(elements, coordinates, indices):

    Pd_index, P_index, Csp2_index, S_index, N_index, O_index, _, C_sub, _ = indices

    geometric_features = {
        #Distances
        'd(P_Pd)':np.linalg.norm(coordinates[Pd_index]-coordinates[P_index]),
        'd(Csp2_Pd)':np.linalg.norm(coordinates[Pd_index]-coordinates[Csp2_index]),
    }

    if S_index is not None:
        geometric_features['d(S_Pd)']=np.linalg.norm(coordinates[Pd_index]-coordinates[S_index])
        geometric_features['d(N_Pd)']=np.linalg.norm(coordinates[Pd_index]-coordinates[N_index])
        geometric_features['d(O_Pd)']=np.linalg.norm(coordinates[Pd_index]-coordinates[O_index])
        geometric_features['d(Csub_Pd)']=np.linalg.norm(coordinates[Pd_index]-coordinates[C_sub])


    return geometric_features

#%%%%%%%%%%%%%%%%%%%%%%%%  Processing raw files   %%%%%%%%%%%%%%%%%%%%%%%%

def featurize_molecule(xyz_file, log_file, nics_log, oriented=False):
    """
    Compute features for a given ligand. 
    Requirements: given by get_index
    
    Return features (dic), features_name (dic).
    """

    electronic_features = electronic_descriptors(log_file, oriented=oriented)
    nics_features = nics_descriptors(nics_log, oriented=oriented)

    steric_features = {}
    geometric_features = {}
    
    try:
        elements, coordinates=morfeus.read_xyz(xyz_file)

        try:
            indices = get_index(elements, coordinates)

            steric_features = steric_descriptors(elements, coordinates, indices)
            geometric_features = geometric_descriptors(elements, coordinates, indices)
        except Exception as e:
            print(f'Could not get electronic and steric features {xyz_file}. Exception: {traceback.format_exc()}')
            return {}

    except:
        print(f'{xyz_file} does not exist.')


    all_features = {}
    all_features.update(electronic_features)
    all_features.update(nics_features)
    all_features.update(steric_features)
    all_features.update(geometric_features)

    features_name = {'electronic':list(electronic_features.keys()),
                     'nics':list(nics_features.keys()),
                     'steric':list(steric_features.keys()),
                     'geometric':list(geometric_features.keys()),
                     'all':list(all_features.keys())}

    return all_features, features_name


def featurize_all_conformers(base_folder, id, oriented=False):
    """
    Work for the file structure generated by SPIDER.
    
    base_folder: root folder containing the molecule folder (not the molecule folder in itself)
    id: id (name) of the molecule (folder)

    prerequist: given by get_index
    """
    try:
        selected_conformers = pd.read_csv(f'{base_folder}/{id}/selected_conformers.log', names=['name'])
    except:
        print(f'{id}: selected_conformers.log does not exist.')
        return pd.DataFrame({'id':[id]}), {}

    selected_conformers['name']=selected_conformers['name'].apply(lambda x: x.replace('.xyz', ''))

    conformers_xyz = [f'{base_folder}/{id}/gopt/{sc}/{sc}_optimized.xyz' for sc in selected_conformers['name']]
    conformers_log = [f'{base_folder}/{id}/gopt/{sc}/{sc}.log' for sc in selected_conformers['name']]
    conformers_nics_log = [f'{base_folder}/{id}/gopt/{sc}/nics/{sc}_nics.log' for sc in selected_conformers['name']]
    
    conformers_features = []
    info = []

    for (xyz, log, nics_log, name) in zip(conformers_xyz, conformers_log, conformers_nics_log, selected_conformers['name']):

        features, names = featurize_molecule(xyz, log, nics_log=nics_log, oriented=oriented)
        
        conformers_features.append(features)
        info.append({'id':id, 'conformer':name.split('_')[-1], 'xyz_file':xyz, 'log_file':log, 'nics_file':nics_log})


    
    conformers_features=pd.DataFrame(conformers_features)
    if conformers_features.empty:
        print(f'{id} no conformers could be featurized.')
        return pd.DataFrame(info), {}

    info = pd.DataFrame(info)

    return pd.concat((info,conformers_features) , axis=1), names

def process_conformers(base_folder, ligand_id):
    ligand_features, features_name = featurize_all_conformers(base_folder, ligand_id, oriented=False)
    return ligand_features


def get_ligand_ids(base_folder, exclude=None):
    files = os.listdir(base_folder)
    ligand_ids = [file for file in files if os.path.isdir(f'{base_folder}/{file}')]

    if exclude:
        ligand_ids = list(set(ligand_ids).difference(set(exclude)))
    
    return ligand_ids


def process_all_ligands(base_folder, output_file, exclude=None, parallel=False):
    ligand_ids = get_ligand_ids(base_folder, exclude=exclude)
    featurized_ligands = []

    if not parallel:
        featurized_ligands = [process_conformers(base_folder, id) for id in ligand_ids]

    else:
        parallel = Parallel(n_jobs=-1, return_as='generator')
        featurized_ligands=parallel(delayed(process_conformers)(base_folder, id) for id in tqdm(ligand_ids))
        featurized_ligands = list(featurized_ligands)

    featurized_ligands=pd.concat(featurized_ligands).reset_index(drop=True)
    featurized_ligands.to_csv(output_file, index=False)
    return featurized_ligands
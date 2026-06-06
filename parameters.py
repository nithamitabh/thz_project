import DeepMIMOv3 as DeepMIMO

parameters = DeepMIMO.default_params()

parameters['scenario'] = 'asu_campus_3p5'
parameters['dataset_folder'] = './'   # path where scenario exists
parameters['active_BS'] = [1]
parameters['num_paths'] = 5

parameters['carrier_freq'] = 300e9
parameters['num_paths'] = 3   # THz sparsity

dataset = DeepMIMO.generate_data(parameters)
H = dataset[0]['user']['channel']
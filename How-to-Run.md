## How to run the code ?

I am not going to explain the details of the code explicitly. If you are in a position to want to change, probably this code is already too easy and obvious for you to understand and make these changes. If there are particular queries, raise an issue and I would love to respond. I would just explain the input parameters that help in running and also what to expect out of the output once ran. I am though working on a Sphinx Documentation which I will replace the temporary site on [gh-pages](http://ragavvenkatesan.github.io/Convolutional-Neural-Networks/). 

**TL;DR** Run __init__.py in src folder. as `python __init__.py` 

There are some parameters that govern the working of the code. They are semantically grouped together in the boilerplate. I will explain most of them here, those that are unexplained are usually easy to understand. I will add more documentation as and when I have time. 

### Optimization Related:
The first set of parameters is `optimization_params`. This contains packaged, the parameters that deal with optimization. Most parameters are easily recognizable in commentary. I will provide more details about others. 
* `mom_type` refers to the type of momentum being used. 
    - `mom_type = 0` implies no momentum and simple gradient descent. 
    - `mom_type = 1` runs Polyak Momentum [3], 
    - `mom_type = 2` runs Nestrov's accelareted gradient [4]. 
* `mom_start` is the momentum that you would need at the beginning of the implementation if you choose to use any momentum. 
* `mom_end` is the momentum at the end after the `mom_interval` th epoch. Momentum runs increases linearly between epoch 0 and epoch `mom_interval` between `mom_start` and `mom_end`. Hinton recommends to start at 0.5 and end at 0.98. 
* `l1_reg` and `l2_reg` are weight coefficients for L1 and L2 norms for all MLP and Regression layers.
* `ada_grad` is a flag that turns ON or OFF adagrad[2]. Similarly the `rms_prop` flag does the same for rms propagation[5].
* `fudge_factor` is a small number added to denominators to avoid division by `0`.
* `objective` is a variable that lets you choose between softmax, negative log likelihood (`0`) and cross-entropy (`1`).

### Files:
Files are defined in `filname_params`. 
* `results_file_name` save the results of classifcation along with predictions and probabilities on that file.
* `error_file_name` saves down the validation error after each epoch.
* `cost_file_name` saves the training cost of the network after each iteration. 
* `confusion_file_name` saves down the confusion matrix. 
* `save_network_name` saved the network down in this name. ( this is not implemented in samosa yet )

### Dataset Parameters:
Parameters related to datasets are defined in `data_params`. They are:
* `type`: the type of data is to be used. The options are 
    - `pkl`, for loading theano tutorials type `pkl.gz` files; `skdata` for using the [skdata](https://jaberg.github.io/skdata/) port, 
    - `mat` for loading custom datasets using Matlab's mat files. For loading `skdata` we have the following datasets available: 
         + `mnist`, 
         + `mnist_noise1` until `_noise6`, 
         + `mnist_bg_images`, 
         + `mnist_bg_rand`, 
         + `mnist_rotated`, 
         + `mnist_rotated_bg`, 
         + `cifar10`, 
         + `caltech101`. 
      
    Use the `loc` variable to supply one of the options above for loading that particular `skdata`. Information on these datasets can be found in [skdata](https://jaberg.github.io/skdata/) page. 

    - For the option `mat`, use loc to provide path to the main folder that contains the dataset. The folder should further contain subfolders 
         + `train`, 
         + `test` and 
         + `valid`, 
      
       each of which should contain data in batches with the nomenclature `batch_1` upto `batch_n`. 
         + `n` in the `batch_n` variable is also to be provided in `batches2train`, `batches2test` and `batches2validate` for train, test and validate respectively.
      
       An example is provided in the git for how the data must be stored within each matfile.  Every epoch will go through `batches2train` number of mat files within each batch loading `batch_size` number of samples on the GPU ( or CPU depending on your theanorc config file ) to run each iteration of descent. 


* `load_batches`: used to load data in batches from `skdata`, if not using, set it to `-1`. As of now used in `caltech101`. 
* `height`, `width`, `channels`: refer to the image itself. An assertion error will be thrown if these conditions are not properly set.



### Network Architecture. 
`arch_params` deals with parameters for the architecture of the network. Use this variable to arrive at a particular network architecture. 
* `n_epochs`: the training runs for these many epochs unless early termination conditions are reached.
* `validate_after_epochs`: one round of validation will be performed after these many epochs.
* `mlp_activations`: is an array. Provide one activation function per MLP layer. Options: `ReLU`, `Sigmoid`, `Softmax` and `Tanh`.
* `cnn_activations`: is an array. Provide one activation function per CNN layer. Options are same as above.
* `dropout`  is a flag for dropout / backprop .Use along with `dropout_rates` an array for various probabilities of dropouts. One for each layer and one for input. The length of this array should be `number of MLP layers + 1`
* `nkerns` is an array that defines the number of feature maps at each CNN layer. This is supplied in the boilerplate.
* `outs` is the number of output softmax nodes (or max-margin) required. Usually defined by number of unique labels to map network outputs to, or number of classes to classify.
* `filter_size` is an array that defines the size of the CNN receptive field. One for each CNN layer. 
* `pooling_size` is an array that defines the CNN pooling size. One for each CNN layer.
* `num_nodes` is an array that defines the number of nodes in each MLP layer. This is also an array, one for each MLP layer.
* `svm_flag`: Flag that defines the last layer. `False` implies logistic regression, `True` implies max-margin hinge loss.  
 
### Visualization parameters.

* `visualize_flag` set True makes the CNN save down filters, activations for random images.
*  `display_flag`  will make image be displayed.


Using only these features one must be able to run some sophisticated network designs. 

*** 
In  this experiment, we have initialised the default freqs in hamil embeddings to be much lower

like 0.1 times the list we had earier with 10,20,.... the reason is that this will rotate in rads
now when we do a RY, we multiply x[k]*freqs[k]*2 , this will be in radians and will rotate the qubit violently


now , we initialised weights andmultiplied by 2*pi, this gives the weights to cover the entire 2*pi space


we used normal random distribution to initiase these weights


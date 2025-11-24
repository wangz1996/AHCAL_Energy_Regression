#!/bin/bash
for ((i=10;i<=120;i+=10));do
    mv MC_pi_${i}_mlp_prediction.root MC_pi_${i}_parnet_prediction.root
done
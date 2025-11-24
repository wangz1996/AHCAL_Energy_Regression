#!/bin/bash
vec=(5 10 20 30 40 50 60 70 80 100)
for i in ${vec[@]};do
{
	root -l -b -q bagging.cxx\($i\)
}
done

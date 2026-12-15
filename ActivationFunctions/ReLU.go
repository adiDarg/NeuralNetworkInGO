package ActivationFunctions

import "gonum.org/v1/gonum/mat"

type ReLU struct{}

func NewReLU() *ReLU {
	return &ReLU{}
}
func (ReLU) Apply(x mat.Vector) mat.Vector {
	var result mat.MutableVector = mat.NewVecDense(x.Len(), nil)
	for i := 0; i < x.Len(); i++ {
		result.SetVec(i, max(0, x.AtVec(i)))
	}
	return result
}
func (ReLU) ApplyDerivative(x mat.Vector) mat.Vector {
	var result mat.MutableVector = mat.NewVecDense(x.Len(), nil)
	for i := 0; i < x.Len(); i++ {
		if x.AtVec(i) > 0 {
			result.SetVec(i, 1)
		} else {
			result.SetVec(i, 0)
		}
	}
	return result
}

func (ReLU) ApplyBatch(x mat.Matrix) mat.Matrix {
	rows, cols := x.Dims()
	result := mat.NewDense(rows, cols, nil)
	for row := range rows {
		for col := range cols {
			result.Set(row, col, max(0, x.At(row, col)))
		}
	}
	return result
}

func (ReLU) ApplyDerivativeBatch(x mat.Matrix) mat.Matrix {
	rows, cols := x.Dims()
	result := mat.NewDense(rows, cols, nil)
	for row := range rows {
		for col := range cols {
			if x.At(row, col) > 0 {
				result.Set(row, col, 1)
			}
		}
	}
	return result
}

package model

import (
	"fmt"
	"math"
	"runtime"
	"sync"
	"unsafe"
)

// Eval executes the graph with the given inputs and returns requested outputs.
func (p *Program) Eval(inputs map[string]*Tensor) (map[string]*Tensor, error) {
	vals := make(map[string]*Tensor, len(p.Nodes)*2)
	for k, v := range inputs {
		vals[k] = v
	}
	uses := make(map[string]int, len(p.ConstUseCnt))
	for k, v := range p.ConstUseCnt {
		uses[k] = v
	}
	get := func(name string) *Tensor {
		if name == "" {
			return nil
		}
		if t, ok := vals[name]; ok {
			return t
		}
		return p.Consts[name]
	}
	for ni, n := range p.Nodes {
		in := make([]*Tensor, len(n.Input))
		for i, name := range n.Input {
			if name == "" {
				continue
			}
			t := get(name)
			if t == nil {
				return nil, fmt.Errorf("onnx node %d (%s %s): missing input %q", ni, n.OpType, n.Name, name)
			}
			in[i] = t
		}
		var outs []*Tensor
		var err error
		switch n.OpType {
		case "Add":
			outs, err = []*Tensor{opBinaryF32(in[0], in[1], func(a, b float32) float32 { return a + b })}, nil
		case "Sub":
			outs, err = []*Tensor{opBinaryF32(in[0], in[1], func(a, b float32) float32 { return a - b })}, nil
		case "Mul":
			outs, err = []*Tensor{opBinaryF32(in[0], in[1], func(a, b float32) float32 { return a * b })}, nil
		case "Div":
			outs, err = []*Tensor{opBinaryF32(in[0], in[1], func(a, b float32) float32 { return a / b })}, nil
		case "Pow":
			outs, err = []*Tensor{opBinaryF32(in[0], in[1], func(a, b float32) float32 { return float32(math.Pow(float64(a), float64(b))) })}, nil
		case "Sqrt":
			if err = expectF32(in[0], "Sqrt"); err == nil {
				x := in[0]
				out := make([]float32, len(x.F32))
				for i, v := range x.F32 {
					out[i] = float32(math.Sqrt(float64(v)))
				}
				outs = []*Tensor{NewF32(x.Shape, out)}
			}
		case "Erf":
			if err = expectF32(in[0], "Erf"); err == nil {
				x := in[0]
				out := make([]float32, len(x.F32))
				for i, v := range x.F32 {
					out[i] = float32(math.Erf(float64(v)))
				}
				outs = []*Tensor{NewF32(x.Shape, out)}
			}
		case "Cast":
			to := DType(n.attrInt("to", 1))
			outs, err = opCast(in[0], to)
		case "Shape":
			dims := make([]int64, len(in[0].Shape))
			for i, d := range in[0].Shape {
				dims[i] = int64(d)
			}
			outs = []*Tensor{NewI64([]int{len(dims)}, dims)}
		case "Gather":
			outs, err = opGather(in[0], in[1], int(n.attrInt("axis", 0)))
		case "Unsqueeze":
			var axes []int64
			if a, ok := n.Attrs["axes"]; ok {
				axes = a.Ints
			} else if len(in) > 1 && in[1] != nil {
				axes = in[1].I64
			}
			outs, err = opUnsqueeze(in[0], axes)
		case "Reshape":
			outs, err = opReshape(in[0], in[1])
		case "Slice":
			outs, err = opSlice(in)
		case "Concat":
			outs, err = opConcat(in, int(n.attrInt("axis", 0)))
		case "Transpose":
			outs, err = opTranspose(in[0], n.attrInts("perm"))
		case "ReduceMean":
			axes := n.attrInts("axes")
			keep := n.attrInt("keepdims", 1) != 0
			outs, err = opReduceMean(in[0], axes, keep)
		case "Softmax":
			outs, err = opSoftmax(in[0], int(n.attrInt("axis", 1)))
		case "MatMul":
			outs, err = opMatMul(in[0], in[1])
		case "MatMulInteger":
			outs, err = opMatMulInteger(in)
		case "DynamicQuantizeLinear":
			outs, err = opDynamicQuantizeLinear(in[0])
		case "DequantizeLinear":
			outs, err = opDequantizeLinear(in, int(n.attrInt("axis", 1)))
		default:
			return nil, fmt.Errorf("onnx: unsupported op %q at node %d (%s)", n.OpType, ni, n.Name)
		}
		if err != nil {
			return nil, fmt.Errorf("onnx node %d (%s %s): %w", ni, n.OpType, n.Name, err)
		}
		if len(outs) != len(n.Output) {
			return nil, fmt.Errorf("onnx node %d (%s): got %d outputs, want %d", ni, n.OpType, len(outs), len(n.Output))
		}
		for i, name := range n.Output {
			if name == "" {
				continue
			}
			vals[name] = outs[i]
		}
		// Release dead activations to keep peak memory bounded.
		for _, name := range n.Input {
			if name == "" {
				continue
			}
			if _, isConst := p.Consts[name]; isConst {
				continue
			}
			uses[name]--
			if uses[name] <= 0 {
				delete(vals, name)
			}
		}
	}
	res := make(map[string]*Tensor, len(p.OutputNames))
	for _, name := range p.OutputNames {
		if t := get(name); t != nil {
			res[name] = t
		}
	}
	return res, nil
}

func expectF32(t *Tensor, op string) error {
	if t == nil || t.DType != Float32 {
		if t == nil {
			return fmt.Errorf("%s: nil input", op)
		}
		return fmt.Errorf("%s: expected float32, got dtype %d", op, t.DType)
	}
	return nil
}

// ---- shapes / broadcasting ----

func broadcastShapes(a, b []int) []int {
	r := len(a)
	if len(b) > r {
		r = len(b)
	}
	out := make([]int, r)
	for i := 0; i < r; i++ {
		da, db := 1, 1
		if ia := i - (r - len(a)); ia >= 0 {
			da = a[ia]
		}
		if ib := i - (r - len(b)); ib >= 0 {
			db = b[ib]
		}
		if da == db {
			out[i] = da
		} else if da == 1 {
			out[i] = db
		} else if db == 1 {
			out[i] = da
		} else {
			// Incompatible; choose max so execution doesn't crash silently, will be
			// caught by index bounds checks in callers.
			out[i] = da
			if db > out[i] {
				out[i] = db
			}
		}
	}
	return out
}

func isLastDimVector(t *Tensor, outLast int) bool {
	if len(t.Shape) == 0 {
		return false
	}
	if t.Shape[len(t.Shape)-1] != outLast {
		return false
	}
	for _, d := range t.Shape[:len(t.Shape)-1] {
		if d != 1 {
			return false
		}
	}
	return true
}

func rowBroadcastOffsets(shape, outShape []int) []int {
	// stride in elements for each output dim; 0 where broadcast
	r := len(outShape)
	strides := make([]int, r)
	// contiguous strides of input
	inStrides := make([]int, len(shape))
	acc := 1
	for i := len(shape) - 1; i >= 0; i-- {
		inStrides[i] = acc
		acc *= shape[i]
	}
	for oi := 0; oi < r; oi++ {
		ii := oi - (r - len(shape))
		if ii < 0 {
			continue
		}
		if shape[ii] == 1 {
			strides[oi] = 0
		} else {
			strides[oi] = inStrides[ii]
		}
	}
	return strides
}

func opBinaryF32(a, b *Tensor, fn func(float32, float32) float32) *Tensor {
	if err := expectF32(a, "binary lhs"); err != nil {
		panic(err)
	}
	if err := expectF32(b, "binary rhs"); err != nil {
		panic(err)
	}
	outShape := broadcastShapes(a.Shape, b.Shape)
	n := shapeNumel(outShape)
	out := make([]float32, n)
	af, bf := a.F32, b.F32
	switch {
	case len(af) == 1 && len(bf) == 1:
		out[0] = fn(af[0], bf[0])
		return NewF32(outShape, out)
	case len(af) == 1:
		av := af[0]
		for i, bv := range bf {
			if i < n {
				out[i] = fn(av, bv)
			}
		}
		return NewF32(outShape, out)
	case len(bf) == 1:
		bv := bf[0]
		for i, av := range af {
			if i < n {
				out[i] = fn(av, bv)
			}
		}
		return NewF32(outShape, out)
	}
	// Common case: one operand broadcasts as a last-dimension vector.
	outLast := outShape[len(outShape)-1]
	if isLastDimVector(b, outLast) && len(af) == n {
		m := len(outShape) - 1
		for i := 0; i < n; i++ {
			out[i] = fn(af[i], bf[i%outLast])
		}
		_ = m
		return NewF32(outShape, out)
	}
	if isLastDimVector(a, outLast) && len(bf) == n {
		for i := 0; i < n; i++ {
			out[i] = fn(af[i%outLast], bf[i])
		}
		return NewF32(outShape, out)
	}
	// General N-D broadcast.
	stA := rowBroadcastOffsets(a.Shape, outShape)
	stB := rowBroadcastOffsets(b.Shape, outShape)
	coords := make([]int, len(outShape))
	for idx := 0; idx < n; idx++ {
		offA, offB := 0, 0
		for d := 0; d < len(outShape); d++ {
			offA += coords[d] * stA[d]
			offB += coords[d] * stB[d]
		}
		if offA < len(af) && offB < len(bf) {
			out[idx] = fn(af[offA], bf[offB])
		}
		// increment coords
		for d := len(outShape) - 1; d >= 0; d-- {
			coords[d]++
			if coords[d] < outShape[d] {
				break
			}
			coords[d] = 0
		}
	}
	return NewF32(outShape, out)
}

// ---- casts ----

func opCast(t *Tensor, to DType) ([]*Tensor, error) {
	if t == nil {
		return nil, fmt.Errorf("Cast: nil input")
	}
	n := t.Numel()
	shape := cloneShape(t.Shape)
	switch to {
	case Float32:
		out := make([]float32, n)
		for i := 0; i < n; i++ {
			switch t.DType {
			case Float32:
				out[i] = t.F32[i]
			case Int64:
				out[i] = float32(t.I64[i])
			case Int32:
				out[i] = float32(t.I32[i])
			case Uint8:
				out[i] = float32(t.U8[i])
			case Int8:
				out[i] = float32(t.I8[i])
			case Bool:
				if t.B[i] {
					out[i] = 1
				}
			default:
				return nil, fmt.Errorf("Cast: unsupported from dtype %d", t.DType)
			}
		}
		return []*Tensor{NewF32(shape, out)}, nil
	case Int64:
		out := make([]int64, n)
		for i := 0; i < n; i++ {
			switch t.DType {
			case Float32:
				out[i] = int64(t.F32[i])
			case Int64:
				out[i] = t.I64[i]
			case Int32:
				out[i] = int64(t.I32[i])
			case Uint8:
				out[i] = int64(t.U8[i])
			case Int8:
				out[i] = int64(t.I8[i])
			}
		}
		return []*Tensor{NewI64(shape, out)}, nil
	case Int32:
		out := make([]int32, n)
		for i := 0; i < n; i++ {
			switch t.DType {
			case Float32:
				out[i] = int32(t.F32[i])
			case Int64:
				out[i] = int32(t.I64[i])
			case Int32:
				out[i] = t.I32[i]
			case Uint8:
				out[i] = int32(t.U8[i])
			case Int8:
				out[i] = int32(t.I8[i])
			}
		}
		return []*Tensor{NewI32(shape, out)}, nil
	case Uint8:
		out := make([]uint8, n)
		for i := 0; i < n; i++ {
			switch t.DType {
			case Float32:
				out[i] = uint8(clampInt(int64(math.RoundToEven(float64(t.F32[i]))), 0, 255))
			case Uint8:
				out[i] = t.U8[i]
			case Int8:
				out[i] = uint8(t.I8[i])
			case Int32:
				out[i] = uint8(t.I32[i])
			case Int64:
				out[i] = uint8(t.I64[i])
			}
		}
		return []*Tensor{NewU8(shape, out)}, nil
	case Int8:
		out := make([]int8, n)
		for i := 0; i < n; i++ {
			switch t.DType {
			case Int8:
				out[i] = t.I8[i]
			case Uint8:
				out[i] = int8(t.U8[i])
			case Int32:
				out[i] = int8(t.I32[i])
			case Int64:
				out[i] = int8(t.I64[i])
			case Float32:
				out[i] = int8(t.F32[i])
			}
		}
		return []*Tensor{NewI8(shape, out)}, nil
	case Bool:
		out := make([]bool, n)
		for i := 0; i < n; i++ {
			switch t.DType {
			case Float32:
				out[i] = t.F32[i] != 0
			case Int64:
				out[i] = t.I64[i] != 0
			case Int32:
				out[i] = t.I32[i] != 0
			case Uint8:
				out[i] = t.U8[i] != 0
			case Int8:
				out[i] = t.I8[i] != 0
			}
		}
		return []*Tensor{&Tensor{DType: Bool, Shape: shape, B: out}}, nil
	default:
		return nil, fmt.Errorf("Cast: unsupported target dtype %d", to)
	}
}

func clampInt(v, lo, hi int64) int64 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func reshapeShared(t *Tensor, shape []int) *Tensor {
	nt := *t
	nt.Shape = cloneShape(shape)
	return &nt
}

// ---- shape manipulation ops ----

func opUnsqueeze(t *Tensor, axes []int64) ([]*Tensor, error) {
	outRank := len(t.Shape) + len(axes)
	if len(axes) == 0 {
		return nil, fmt.Errorf("Unsqueeze: missing axes")
	}
	ins := make([]int, 0, outRank)
	seen := make([]bool, outRank)
	for _, a := range axes {
		ax := int(a)
		if ax < 0 {
			ax += outRank
		}
		if ax < 0 || ax >= outRank || seen[ax] {
			return nil, fmt.Errorf("Unsqueeze: invalid axis %d", a)
		}
		seen[ax] = true
		ins = append(ins, ax)
	}
	// axes order doesn't matter for insertion positions in output rank
	out := make([]int, 0, outRank)
	src := 0
	for i := 0; i < outRank; i++ {
		if seen[i] {
			out = append(out, 1)
		} else {
			if src >= len(t.Shape) {
				return nil, fmt.Errorf("Unsqueeze: bad shape")
			}
			out = append(out, t.Shape[src])
			src++
		}
	}
	return []*Tensor{reshapeShared(t, out)}, nil
}

func opReshape(t *Tensor, shapeT *Tensor) ([]*Tensor, error) {
	if shapeT.DType != Int64 {
		return nil, fmt.Errorf("Reshape: shape must be int64, got %d", shapeT.DType)
	}
	target := make([]int, len(shapeT.I64))
	neg := -1
	for i, v := range shapeT.I64 {
		if v == -1 {
			if neg >= 0 {
				return nil, fmt.Errorf("Reshape: multiple -1")
			}
			neg = i
			target[i] = -1
		} else if v == 0 && i < len(t.Shape) {
			target[i] = t.Shape[i]
		} else {
			target[i] = int(v)
		}
	}
	total := t.Numel()
	known := 1
	for _, d := range target {
		if d != -1 {
			if d < 0 {
				return nil, fmt.Errorf("Reshape: negative dim %d", d)
			}
			known *= d
		}
	}
	if neg >= 0 {
		if known == 0 || total%known != 0 {
			return nil, fmt.Errorf("Reshape: cannot infer -1 (total=%d known=%d)", total, known)
		}
		target[neg] = total / known
	}
	if shapeNumel(target) != total {
		return nil, fmt.Errorf("Reshape: element count mismatch %d != %d", shapeNumel(target), total)
	}
	return []*Tensor{reshapeShared(t, target)}, nil
}

func opGather(data, indices *Tensor, axis int) ([]*Tensor, error) {
	if len(data.Shape) == 0 {
		return nil, fmt.Errorf("Gather: scalar data")
	}
	if axis < 0 {
		axis += len(data.Shape)
	}
	if axis < 0 || axis >= len(data.Shape) {
		return nil, fmt.Errorf("Gather: invalid axis %d", axis)
	}
	var idx []int64
	switch indices.DType {
	case Int64:
		idx = indices.I64
	case Int32:
		idx = make([]int64, len(indices.I32))
		for i, v := range indices.I32 {
			idx[i] = int64(v)
		}
	default:
		return nil, fmt.Errorf("Gather: indices dtype %d unsupported", indices.DType)
	}
	outShape := make([]int, 0, len(data.Shape)-1+len(indices.Shape))
	outShape = append(outShape, data.Shape[:axis]...)
	outShape = append(outShape, indices.Shape...)
	outShape = append(outShape, data.Shape[axis+1:]...)
	outer := 1
	for _, d := range data.Shape[:axis] {
		outer *= d
	}
	inner := 1
	for _, d := range data.Shape[axis+1:] {
		inner *= d
	}
	dim := data.Shape[axis]
	nIdx := len(idx)
	outT := &Tensor{DType: data.DType, Shape: outShape}
	switch data.DType {
	case Uint8:
		out := make([]uint8, outer*nIdx*inner)
		for o := 0; o < outer; o++ {
			for j := 0; j < nIdx; j++ {
				k := idx[j]
				if k < 0 {
					k += int64(dim)
				}
				if k < 0 || k >= int64(dim) {
					return nil, fmt.Errorf("Gather: index %d out of range [0,%d)", idx[j], dim)
				}
				src := (o*dim + int(k)) * inner
				dst := (o*nIdx + j) * inner
				copy(out[dst:dst+inner], data.U8[src:src+inner])
			}
		}
		outT.U8 = out
	case Int8:
		out := make([]int8, outer*nIdx*inner)
		for o := 0; o < outer; o++ {
			for j := 0; j < nIdx; j++ {
				k := idx[j]
				if k < 0 {
					k += int64(dim)
				}
				if k < 0 || k >= int64(dim) {
					return nil, fmt.Errorf("Gather: index %d out of range", idx[j])
				}
				src := (o*dim + int(k)) * inner
				dst := (o*nIdx + j) * inner
				copy(out[dst:dst+inner], data.I8[src:src+inner])
			}
		}
		outT.I8 = out
	case Float32:
		out := make([]float32, outer*nIdx*inner)
		for o := 0; o < outer; o++ {
			for j := 0; j < nIdx; j++ {
				k := idx[j]
				if k < 0 {
					k += int64(dim)
				}
				if k < 0 || k >= int64(dim) {
					return nil, fmt.Errorf("Gather: index %d out of range", idx[j])
				}
				src := (o*dim + int(k)) * inner
				dst := (o*nIdx + j) * inner
				copy(out[dst:dst+inner], data.F32[src:src+inner])
			}
		}
		outT.F32 = out
	case Int64:
		out := make([]int64, outer*nIdx*inner)
		for o := 0; o < outer; o++ {
			for j := 0; j < nIdx; j++ {
				k := idx[j]
				if k < 0 {
					k += int64(dim)
				}
				if k < 0 || k >= int64(dim) {
					return nil, fmt.Errorf("Gather: index %d out of range", idx[j])
				}
				src := (o*dim + int(k)) * inner
				dst := (o*nIdx + j) * inner
				copy(out[dst:dst+inner], data.I64[src:src+inner])
			}
		}
		outT.I64 = out
	default:
		return nil, fmt.Errorf("Gather: unsupported data dtype %d", data.DType)
	}
	return []*Tensor{outT}, nil
}

func stridesOf(shape []int) []int {
	st := make([]int, len(shape))
	acc := 1
	for i := len(shape) - 1; i >= 0; i-- {
		st[i] = acc
		acc *= shape[i]
	}
	return st
}

func opSlice(in []*Tensor) ([]*Tensor, error) {
	if len(in) < 3 {
		return nil, fmt.Errorf("Slice: need data, starts, ends")
	}
	data := in[0]
	starts := in[1].I64
	ends := in[2].I64
	var axes, steps []int64
	if len(in) > 3 && in[3] != nil {
		axes = in[3].I64
	} else {
		axes = make([]int64, len(starts))
		for i := range axes {
			axes[i] = int64(i)
		}
	}
	if len(in) > 4 && in[4] != nil {
		steps = in[4].I64
	} else {
		steps = make([]int64, len(starts))
		for i := range steps {
			steps[i] = 1
		}
	}
	rank := len(data.Shape)
	startV := make([]int, rank)
	endV := make([]int, rank)
	stepV := make([]int, rank)
	for i := 0; i < rank; i++ {
		startV[i] = 0
		endV[i] = data.Shape[i]
		stepV[i] = 1
	}
	for i := range starts {
		ax := int(axes[i])
		if ax < 0 {
			ax += rank
		}
		if ax < 0 || ax >= rank {
			return nil, fmt.Errorf("Slice: invalid axis %d", axes[i])
		}
		n := data.Shape[ax]
		step := int(steps[i])
		if step == 0 {
			return nil, fmt.Errorf("Slice: step 0")
		}
		s, e := int(starts[i]), int(ends[i])
		if s < 0 {
			s += n
		}
		if e < 0 {
			e += n
		}
		if step > 0 {
			if s < 0 {
				s = 0
			}
			if s > n {
				s = n
			}
			if e < 0 {
				e = 0
			}
			if e > n {
				e = n
			}
		} else {
			if s < -1 {
				s = -1
			}
			if s > n-1 {
				s = n - 1
			}
			if e < -1 {
				e = -1
			}
			if e > n-1 {
				e = n - 1
			}
		}
		startV[ax], endV[ax], stepV[ax] = s, e, step
	}
	outShape := make([]int, rank)
	for d := 0; d < rank; d++ {
		if stepV[d] > 0 {
			l := endV[d] - startV[d]
			if l < 0 {
				l = 0
			}
			l = (l + stepV[d] - 1) / stepV[d]
			outShape[d] = l
		} else {
			l := startV[d] - endV[d]
			if l < 0 {
				l = 0
			}
			l = (l + (-stepV[d]) - 1) / (-stepV[d])
			outShape[d] = l
		}
	}
	n := shapeNumel(outShape)
	inSt := stridesOf(data.Shape)
	outT := &Tensor{DType: data.DType, Shape: outShape}
	coords := make([]int, rank)
	offset := func() int {
		off := 0
		for d := 0; d < rank; d++ {
			idx := startV[d] + coords[d]*stepV[d]
			off += idx * inSt[d]
		}
		return off
	}
	switch data.DType {
	case Int64:
		out := make([]int64, n)
		for i := 0; i < n; i++ {
			out[i] = data.I64[offset()]
			for d := rank - 1; d >= 0; d-- {
				coords[d]++
				if coords[d] < outShape[d] {
					break
				}
				coords[d] = 0
			}
		}
		outT.I64 = out
	case Float32:
		out := make([]float32, n)
		for i := 0; i < n; i++ {
			out[i] = data.F32[offset()]
			for d := rank - 1; d >= 0; d-- {
				coords[d]++
				if coords[d] < outShape[d] {
					break
				}
				coords[d] = 0
			}
		}
		outT.F32 = out
	case Uint8:
		out := make([]uint8, n)
		for i := 0; i < n; i++ {
			out[i] = data.U8[offset()]
			for d := rank - 1; d >= 0; d-- {
				coords[d]++
				if coords[d] < outShape[d] {
					break
				}
				coords[d] = 0
			}
		}
		outT.U8 = out
	case Int8:
		out := make([]int8, n)
		for i := 0; i < n; i++ {
			out[i] = data.I8[offset()]
			for d := rank - 1; d >= 0; d-- {
				coords[d]++
				if coords[d] < outShape[d] {
					break
				}
				coords[d] = 0
			}
		}
		outT.I8 = out
	default:
		return nil, fmt.Errorf("Slice: unsupported dtype %d", data.DType)
	}
	return []*Tensor{outT}, nil
}

func opConcat(in []*Tensor, axis int) ([]*Tensor, error) {
	if len(in) == 0 {
		return nil, fmt.Errorf("Concat: no inputs")
	}
	rank := len(in[0].Shape)
	if rank == 0 {
		return nil, fmt.Errorf("Concat: scalar input")
	}
	if axis < 0 {
		axis += rank
	}
	if axis < 0 || axis >= rank {
		return nil, fmt.Errorf("Concat: invalid axis %d", axis)
	}
	dt := in[0].DType
	outShape := cloneShape(in[0].Shape)
	sumAxis := 0
	for _, t := range in {
		if t.DType != dt {
			return nil, fmt.Errorf("Concat: dtype mismatch")
		}
		if len(t.Shape) != rank {
			return nil, fmt.Errorf("Concat: rank mismatch")
		}
		sumAxis += t.Shape[axis]
	}
	outShape[axis] = sumAxis
	outer := 1
	for _, d := range outShape[:axis] {
		outer *= d
	}
	inner := 1
	for _, d := range outShape[axis+1:] {
		inner *= d
	}
	outT := &Tensor{DType: dt, Shape: outShape}
	switch dt {
	case Int64:
		out := make([]int64, shapeNumel(outShape))
		dstOff := 0
		for o := 0; o < outer; o++ {
			for _, t := range in {
				chunk := t.Shape[axis] * inner
				src := o * chunk
				copy(out[dstOff:dstOff+chunk], t.I64[src:src+chunk])
				dstOff += chunk
			}
		}
		outT.I64 = out
	case Float32:
		out := make([]float32, shapeNumel(outShape))
		dstOff := 0
		for o := 0; o < outer; o++ {
			for _, t := range in {
				chunk := t.Shape[axis] * inner
				src := o * chunk
				copy(out[dstOff:dstOff+chunk], t.F32[src:src+chunk])
				dstOff += chunk
			}
		}
		outT.F32 = out
	case Int32:
		out := make([]int32, shapeNumel(outShape))
		dstOff := 0
		for o := 0; o < outer; o++ {
			for _, t := range in {
				chunk := t.Shape[axis] * inner
				src := o * chunk
				copy(out[dstOff:dstOff+chunk], t.I32[src:src+chunk])
				dstOff += chunk
			}
		}
		outT.I32 = out
	default:
		return nil, fmt.Errorf("Concat: unsupported dtype %d", dt)
	}
	return []*Tensor{outT}, nil
}

func opTranspose(t *Tensor, perm []int64) ([]*Tensor, error) {
	if err := expectF32(t, "Transpose"); err != nil {
		return nil, err
	}
	rank := len(t.Shape)
	if len(perm) == 0 {
		perm = make([]int64, rank)
		for i := range perm {
			perm[i] = int64(rank - 1 - i)
		}
	}
	if len(perm) != rank {
		return nil, fmt.Errorf("Transpose: perm rank mismatch")
	}
	outShape := make([]int, rank)
	for i, p := range perm {
		outShape[i] = t.Shape[p]
	}
	inSt := stridesOf(t.Shape)
	outSt := make([]int, rank)
	for i, p := range perm {
		outSt[i] = inSt[p]
	}
	n := t.Numel()
	out := make([]float32, n)
	coords := make([]int, rank)
	for oi := 0; oi < n; oi++ {
		off := 0
		for d := 0; d < rank; d++ {
			off += coords[d] * outSt[d]
		}
		out[oi] = t.F32[off]
		for d := rank - 1; d >= 0; d-- {
			coords[d]++
			if coords[d] < outShape[d] {
				break
			}
			coords[d] = 0
		}
	}
	return []*Tensor{NewF32(outShape, out)}, nil
}

func opReduceMean(t *Tensor, axes []int64, keepdims bool) ([]*Tensor, error) {
	if err := expectF32(t, "ReduceMean"); err != nil {
		return nil, err
	}
	rank := len(t.Shape)
	if len(axes) == 0 {
		axes = make([]int64, rank)
		for i := range axes {
			axes[i] = int64(i)
		}
	}
	reduced := make([]bool, rank)
	count := 1
	for _, a := range axes {
		ax := int(a)
		if ax < 0 {
			ax += rank
		}
		if ax < 0 || ax >= rank {
			return nil, fmt.Errorf("ReduceMean: invalid axis %d", a)
		}
		if !reduced[ax] {
			reduced[ax] = true
			count *= t.Shape[ax]
		}
	}
	// Fast path: reduce over last axis only (all LayerNorms).
	if reduced[rank-1] && count == t.Shape[rank-1] && len(axes) == 1 {
		last := t.Shape[rank-1]
		outer := t.Numel() / last
		var outShape []int
		if keepdims {
			outShape = cloneShape(t.Shape)
			outShape[rank-1] = 1
		} else {
			outShape = cloneShape(t.Shape[:rank-1])
		}
		out := make([]float32, outer)
		inv := float32(1) / float32(last)
		for o := 0; o < outer; o++ {
			row := t.F32[o*last : (o+1)*last]
			var sum float32
			for _, v := range row {
				sum += v
			}
			out[o] = sum * inv
		}
		return []*Tensor{NewF32(outShape, out)}, nil
	}
	var outShape []int
	if keepdims {
		outShape = cloneShape(t.Shape)
		for i := range outShape {
			if reduced[i] {
				outShape[i] = 1
			}
		}
	} else {
		for i, d := range t.Shape {
			if !reduced[i] {
				outShape = append(outShape, d)
			}
		}
	}
	nOut := shapeNumel(outShape)
	out := make([]float32, nOut)
	outSt := stridesOf(outShape)
	coords := make([]int, rank)
	for i := 0; i < t.Numel(); i++ {
		off := 0
		oc := 0
		for d := 0; d < rank; d++ {
			if reduced[d] {
				if keepdims {
					oc++
				}
			} else {
				off += coords[d] * outSt[oc]
				oc++
			}
		}
		out[off] += t.F32[i]
		for d := rank - 1; d >= 0; d-- {
			coords[d]++
			if coords[d] < t.Shape[d] {
				break
			}
			coords[d] = 0
		}
	}
	inv := float32(1) / float32(count)
	for i := range out {
		out[i] *= inv
	}
	return []*Tensor{NewF32(outShape, out)}, nil
}

func opSoftmax(t *Tensor, axis int) ([]*Tensor, error) {
	if err := expectF32(t, "Softmax"); err != nil {
		return nil, err
	}
	rank := len(t.Shape)
	if rank == 0 {
		return []*Tensor{NewF32(t.Shape, []float32{1})}, nil
	}
	if axis < 0 {
		axis += rank
	}
	if axis < 0 || axis >= rank {
		return nil, fmt.Errorf("Softmax: invalid axis %d", axis)
	}
	axisSize := t.Shape[axis]
	outer := 1
	for _, d := range t.Shape[:axis] {
		outer *= d
	}
	inner := 1
	for _, d := range t.Shape[axis+1:] {
		inner *= d
	}
	out := make([]float32, len(t.F32))
	for o := 0; o < outer; o++ {
		base := o * axisSize * inner
		for in := 0; in < inner; in++ {
			mx := float32(math.Inf(-1))
			for a := 0; a < axisSize; a++ {
				v := t.F32[base+a*inner+in]
				if v > mx {
					mx = v
				}
			}
			var sum float64
			for a := 0; a < axisSize; a++ {
				e := math.Exp(float64(t.F32[base+a*inner+in] - mx))
				out[base+a*inner+in] = float32(e)
				sum += e
			}
			inv := float32(1 / sum)
			for a := 0; a < axisSize; a++ {
				out[base+a*inner+in] *= inv
			}
		}
	}
	return []*Tensor{NewF32(t.Shape, out)}, nil
}

// ---- matmuls ----

func opMatMul(a, b *Tensor) ([]*Tensor, error) {
	if err := expectF32(a, "MatMul lhs"); err != nil {
		return nil, err
	}
	if err := expectF32(b, "MatMul rhs"); err != nil {
		return nil, err
	}
	if len(a.Shape) < 2 || len(b.Shape) < 2 {
		return nil, fmt.Errorf("MatMul: rank < 2 unsupported")
	}
	ra, rb := len(a.Shape), len(b.Shape)
	M, K := a.Shape[ra-2], a.Shape[ra-1]
	K2, N := b.Shape[rb-2], b.Shape[rb-1]
	if K != K2 {
		return nil, fmt.Errorf("MatMul: K mismatch %d != %d", K, K2)
	}
	aBatch := a.Shape[:ra-2]
	bBatch := b.Shape[:rb-2]
	outBatch := broadcastShapes(aBatch, bBatch)
	outShape := append(append([]int{}, outBatch...), M, N)
	// batch strides (in elements) aligned to outBatch
	batchStrides := func(inBatch []int, unit int) []int {
		r := len(outBatch)
		st := make([]int, r)
		inStr := make([]int, len(inBatch))
		acc := 1
		for i := len(inBatch) - 1; i >= 0; i-- {
			inStr[i] = acc * unit
			acc *= inBatch[i]
		}
		for oi := 0; oi < r; oi++ {
			ii := oi - (r - len(inBatch))
			if ii < 0 {
				continue
			}
			if inBatch[ii] == 1 {
				st[oi] = 0
			} else {
				st[oi] = inStr[ii]
			}
		}
		return st
	}
	stA := batchStrides(aBatch, M*K)
	stB := batchStrides(bBatch, K*N)
	out := make([]float32, shapeNumel(outShape))
	nb := shapeNumel(outBatch)
	coords := make([]int, len(outBatch))
	for bi := 0; bi < nb; bi++ {
		offA, offB := 0, 0
		for d := range outBatch {
			offA += coords[d] * stA[d]
			offB += coords[d] * stB[d]
		}
		A := a.F32[offA : offA+M*K]
		B := b.F32[offB : offB+K*N]
		C := out[bi*M*N : (bi+1)*M*N]
		for i := 0; i < M; i++ {
			cRow := C[i*N : (i+1)*N]
			aRow := A[i*K : (i+1)*K]
			for k := 0; k < K; k++ {
				av := aRow[k]
				if av == 0 {
					continue
				}
				bRow := B[k*N : (k+1)*N]
				for j := 0; j < N; j++ {
					cRow[j] += av * bRow[j]
				}
			}
		}
		for d := len(outBatch) - 1; d >= 0; d-- {
			coords[d]++
			if coords[d] < outBatch[d] {
				break
			}
			coords[d] = 0
		}
	}
	return []*Tensor{NewF32(outShape, out)}, nil
}

func intVal(t *Tensor) int32 {
	if t == nil {
		return 0
	}
	switch t.DType {
	case Uint8:
		return int32(t.U8[0])
	case Int8:
		return int32(t.I8[0])
	case Int32:
		return t.I32[0]
	case Int64:
		return int32(t.I64[0])
	}
	return 0
}

func opMatMulInteger(in []*Tensor) ([]*Tensor, error) {
	if len(in) < 2 {
		return nil, fmt.Errorf("MatMulInteger: need 2+ inputs")
	}
	a, b := in[0], in[1]
	if len(a.Shape) < 2 || len(b.Shape) != 2 {
		return nil, fmt.Errorf("MatMulInteger: unsupported shapes a=%v b=%v", a.Shape, b.Shape)
	}
	K := a.Shape[len(a.Shape)-1]
	K2, N := b.Shape[0], b.Shape[1]
	if K != K2 {
		return nil, fmt.Errorf("MatMulInteger: K mismatch %d != %d", K, K2)
	}
	var azp int32
	if len(in) > 2 && in[2] != nil {
		azp = intVal(in[2])
	}
	var bzp []int32
	bzpZero := true
	if len(in) > 3 && in[3] != nil {
		t := in[3]
		if t.Numel() > 1 {
			if t.Numel() != N {
				return nil, fmt.Errorf("MatMulInteger: B zero_point size %d != N %d", t.Numel(), N)
			}
			bzp = make([]int32, t.Numel())
			for i := range bzp {
				switch t.DType {
				case Int8:
					bzp[i] = int32(t.I8[i])
				case Uint8:
					bzp[i] = int32(t.U8[i])
				case Int32:
					bzp[i] = t.I32[i]
				case Int64:
					bzp[i] = int32(t.I64[i])
				}
				if bzp[i] != 0 {
					bzpZero = false
				}
			}
		} else {
			v := intVal(t)
			if v != 0 {
				bzp = []int32{v}
				bzpZero = false
			}
		}
	}
	rows := shapeNumel(a.Shape[:len(a.Shape)-1])
	outShape := append(cloneShape(a.Shape[:len(a.Shape)-1]), N)
	out := make([]int32, rows*N)

	// Fast path: constant int8 weights were pre-transposed to [N,K] at load time.
	// We center A once per call, then compute register-accumulated dot products
	// over contiguous weight columns with row/column tiling and 8x unrolling.
	if b.DType == Int8 && len(b.bTransposed) == K*N && (a.DType == Uint8 || a.DType == Int8) && a.Numel() == rows*K {
		bufPtr := centeredBufPool.Get().(*[]int32)
		buf := *bufPtr
		if cap(buf) < rows*K {
			buf = make([]int32, rows*K)
		} else {
			buf = buf[:rows*K]
		}
		var rowSums []int32
		if !bzpZero {
			rowSums = make([]int32, rows)
		}
		switch a.DType {
		case Uint8:
			if bzpZero {
				for i, v := range a.U8[:rows*K] {
					buf[i] = int32(v) - azp
				}
			} else {
				for i, v := range a.U8[:rows*K] {
					c := int32(v) - azp
					buf[i] = c
					rowSums[i/K] += c
				}
			}
		case Int8:
			if bzpZero {
				for i, v := range a.I8[:rows*K] {
					buf[i] = int32(v) - azp
				}
			} else {
				for i, v := range a.I8[:rows*K] {
					c := int32(v) - azp
					buf[i] = c
					rowSums[i/K] += c
				}
			}
		}
		bt := b.bTransposed
		const rowBlock = 8
		work := int64(rows) * int64(K) * int64(N)
		workers := runtime.GOMAXPROCS(0)
		if workers > N {
			workers = N
		}
		if workers < 1 {
			workers = 1
		}
		if work < 200000 || workers == 1 {
			workers = 1
		}
		processCols := func(j0, j1 int) {
			for r0 := 0; r0 < rows; r0 += rowBlock {
				r1 := r0 + rowBlock
				if r1 > rows {
					r1 = rows
				}
				for j := j0; j < j1; j++ {
					if j < 0 || j >= N {
						continue
					}
					bStart := j * K
					bRow := bt[bStart : bStart+K]
					var bzv int32
					if !bzpZero {
						bzv = bzpAt(bzp, j)
					}
					for r := r0; r < r1; r++ {
						// Unsafe pointer walk keeps the hot dot-product loop free of
						// Go's per-access bounds checks; indices are validated above.
						ap := unsafe.Pointer(&buf[r*K])
						bp := unsafe.Pointer(&bRow[0])
						var s0, s1, s2, s3 int32
						k := 0
						for ; k+8 <= K; k += 8 {
							s0 += *(*int32)(ap) * int32(*(*int8)(bp))
							s1 += *(*int32)(unsafe.Add(ap, 4)) * int32(*(*int8)(unsafe.Add(bp, 1)))
							s2 += *(*int32)(unsafe.Add(ap, 8)) * int32(*(*int8)(unsafe.Add(bp, 2)))
							s3 += *(*int32)(unsafe.Add(ap, 12)) * int32(*(*int8)(unsafe.Add(bp, 3)))
							s0 += *(*int32)(unsafe.Add(ap, 16)) * int32(*(*int8)(unsafe.Add(bp, 4)))
							s1 += *(*int32)(unsafe.Add(ap, 20)) * int32(*(*int8)(unsafe.Add(bp, 5)))
							s2 += *(*int32)(unsafe.Add(ap, 24)) * int32(*(*int8)(unsafe.Add(bp, 6)))
							s3 += *(*int32)(unsafe.Add(ap, 28)) * int32(*(*int8)(unsafe.Add(bp, 7)))
							ap = unsafe.Add(ap, 32)
							bp = unsafe.Add(bp, 8)
						}
						for ; k < K; k++ {
							s0 += *(*int32)(ap) * int32(*(*int8)(bp))
							ap = unsafe.Add(ap, 4)
							bp = unsafe.Add(bp, 1)
						}
						sum := s0 + s1 + s2 + s3
						if !bzpZero {
							sum -= bzv * rowSums[r]
						}
						out[r*N+j] = sum
					}
				}
			}
		}
		if workers == 1 {
			processCols(0, N)
		} else {
			var wg sync.WaitGroup
			for w := 0; w < workers; w++ {
				j0 := w * N / workers
				j1 := (w + 1) * N / workers
				if j0 == j1 {
					continue
				}
				wg.Add(1)
				go func(a0, a1 int) {
					defer wg.Done()
					processCols(a0, a1)
				}(j0, j1)
			}
			wg.Wait()
		}
		*bufPtr = buf[:0]
		centeredBufPool.Put(bufPtr)
		return []*Tensor{NewI32(outShape, out)}, nil
	}

	// Generic fallback (non-constant / non-int8 weights).
	var aDataU8 []uint8
	var aDataI8 []int8
	switch a.DType {
	case Uint8:
		aDataU8 = a.U8
	case Int8:
		aDataI8 = a.I8
	default:
		return nil, fmt.Errorf("MatMulInteger: unsupported A dtype %d", a.DType)
	}
	var bDataI8 []int8
	var bDataU8 []uint8
	switch b.DType {
	case Int8:
		bDataI8 = b.I8
	case Uint8:
		bDataU8 = b.U8
	default:
		return nil, fmt.Errorf("MatMulInteger: unsupported B dtype %d", b.DType)
	}
	for r := 0; r < rows; r++ {
		outRow := out[r*N : (r+1)*N]
		aBase := r * K
		for k := 0; k < K; k++ {
			var av int32
			if aDataU8 != nil {
				av = int32(aDataU8[aBase+k]) - azp
			} else {
				av = int32(aDataI8[aBase+k]) - azp
			}
			if av == 0 {
				continue
			}
			bBase := k * N
			for j := 0; j < N; j++ {
				var bv int32
				if bDataI8 != nil {
					bv = int32(bDataI8[bBase+j])
				} else {
					bv = int32(bDataU8[bBase+j])
				}
				if !bzpZero {
					bv -= bzpAt(bzp, j)
				}
				outRow[j] += av * bv
			}
		}
	}
	return []*Tensor{NewI32(outShape, out)}, nil
}

var centeredBufPool = sync.Pool{
	New: func() any {
		b := make([]int32, 0, 16*1024)
		return &b
	},
}

func bzpAt(bzp []int32, j int) int32 {
	if len(bzp) == 0 {
		return 0
	}
	if len(bzp) == 1 {
		return bzp[0]
	}
	return bzp[j]
}

// ---- quantization ops ----

func opDynamicQuantizeLinear(t *Tensor) ([]*Tensor, error) {
	if err := expectF32(t, "DynamicQuantizeLinear"); err != nil {
		return nil, err
	}
	x := t.F32
	minV, maxV := float32(0), float32(0)
	for _, v := range x {
		if v < minV {
			minV = v
		}
		if v > maxV {
			maxV = v
		}
	}
	scale := (maxV - minV) / 255
	if scale == 0 {
		scale = 1
	}
	zpF := math.RoundToEven(float64(-minV / scale))
	zp := uint8(clampInt(int64(zpF), 0, 255))
	out := make([]uint8, len(x))
	for i, v := range x {
		q := math.RoundToEven(float64(v/scale)) + float64(zp)
		if q < 0 {
			out[i] = 0
		} else if q > 255 {
			out[i] = 255
		} else {
			out[i] = uint8(q)
		}
	}
	return []*Tensor{
		NewU8(t.Shape, out),
		NewScalarF32(scale),
		NewScalarU8(zp),
	}, nil
}

func opDequantizeLinear(in []*Tensor, axis int) ([]*Tensor, error) {
	if len(in) < 2 {
		return nil, fmt.Errorf("DequantizeLinear: need x, scale")
	}
	x := in[0]
	scale := in[1]
	var zp *Tensor
	if len(in) > 2 {
		zp = in[2]
	}
	if x.DType != Uint8 && x.DType != Int8 {
		return nil, fmt.Errorf("DequantizeLinear: unsupported x dtype %d", x.DType)
	}
	n := x.Numel()
	out := make([]float32, n)
	sc := scale.F32
	getX := func(i int) float32 {
		if x.DType == Uint8 {
			return float32(x.U8[i])
		}
		return float32(x.I8[i])
	}
	getZP := func(i int) float32 {
		if zp == nil {
			return 0
		}
		switch zp.DType {
		case Uint8:
			return float32(zp.U8[i])
		case Int8:
			return float32(zp.I8[i])
		case Int32:
			return float32(zp.I32[i])
		case Int64:
			return float32(zp.I64[i])
		}
		return 0
	}
	if len(sc) == 1 {
		s := sc[0]
		if zp == nil || zp.Numel() == 1 {
			z := getZP(0)
			for i := 0; i < n; i++ {
				out[i] = (getX(i) - z) * s
			}
		} else {
			rank := len(x.Shape)
			if axis < 0 {
				axis += rank
			}
			outer, axisDim, inner := 1, x.Shape[axis], 1
			for _, d := range x.Shape[:axis] {
				outer *= d
			}
			for _, d := range x.Shape[axis+1:] {
				inner *= d
			}
			if zp.Numel() != axisDim {
				return nil, fmt.Errorf("DequantizeLinear: zp size mismatch")
			}
			for o := 0; o < outer; o++ {
				for a := 0; a < axisDim; a++ {
					z := getZP(a)
					base := (o*axisDim + a) * inner
					for j := 0; j < inner; j++ {
						out[base+j] = (getX(base+j) - z) * s
					}
				}
			}
		}
		return []*Tensor{NewF32(x.Shape, out)}, nil
	}
	// per-axis scale
	rank := len(x.Shape)
	if axis < 0 {
		axis += rank
	}
	if axis < 0 || axis >= rank {
		return nil, fmt.Errorf("DequantizeLinear: invalid axis")
	}
	outer, axisDim, inner := 1, x.Shape[axis], 1
	for _, d := range x.Shape[:axis] {
		outer *= d
	}
	for _, d := range x.Shape[axis+1:] {
		inner *= d
	}
	if len(sc) != axisDim {
		return nil, fmt.Errorf("DequantizeLinear: scale size %d != axis dim %d", len(sc), axisDim)
	}
	zpScalar := zp != nil && zp.Numel() == 1
	zpPerAxis := zp != nil && zp.Numel() == axisDim
	if zp != nil && !zpScalar && !zpPerAxis {
		return nil, fmt.Errorf("DequantizeLinear: zp size mismatch")
	}
	for o := 0; o < outer; o++ {
		for a := 0; a < axisDim; a++ {
			s := sc[a]
			var z float32
			if zp != nil {
				if zpScalar {
					z = getZP(0)
				} else {
					z = getZP(a)
				}
			}
			base := (o*axisDim + a) * inner
			for j := 0; j < inner; j++ {
				out[base+j] = (getX(base+j) - z) * s
			}
		}
	}
	return []*Tensor{NewF32(x.Shape, out)}, nil
}

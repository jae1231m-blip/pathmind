package model

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
)

// DType mirrors the subset of ONNX TensorProto.DataType used by MiniLM INT8.
type DType int32

const (
	Float32 DType = 1
	Uint8   DType = 2
	Int8    DType = 3
	Int32   DType = 6
	Int64   DType = 7
	Bool    DType = 9
)

// Tensor is a tiny dense tensor. Only the slice matching DType is populated.
type Tensor struct {
	name  string
	DType DType
	Shape []int
	F32   []float32
	I64   []int64
	I32   []int32
	U8    []uint8
	I8    []int8
	B     []bool

	// bTransposed caches a constant MatMulInteger weight B in [N,K] layout so
	// each output column is a contiguous K-length int8 vector.
	bTransposed []int8
}

func shapeNumel(shape []int) int {
	n := 1
	for _, d := range shape {
		if d < 0 {
			return 0
		}
		n *= d
	}
	return n
}

func Numel(shape []int) int { return shapeNumel(shape) }

func cloneShape(s []int) []int {
	if s == nil {
		return nil
	}
	out := make([]int, len(s))
	copy(out, s)
	return out
}

func NewF32(shape []int, data []float32) *Tensor {
	return &Tensor{DType: Float32, Shape: cloneShape(shape), F32: data}
}

func NewI64(shape []int, data []int64) *Tensor {
	return &Tensor{DType: Int64, Shape: cloneShape(shape), I64: data}
}

func NewI32(shape []int, data []int32) *Tensor {
	return &Tensor{DType: Int32, Shape: cloneShape(shape), I32: data}
}

func NewU8(shape []int, data []uint8) *Tensor {
	return &Tensor{DType: Uint8, Shape: cloneShape(shape), U8: data}
}

func NewI8(shape []int, data []int8) *Tensor {
	return &Tensor{DType: Int8, Shape: cloneShape(shape), I8: data}
}

func NewScalarF32(v float32) *Tensor { return NewF32(nil, []float32{v}) }
func NewScalarI64(v int64) *Tensor   { return NewI64(nil, []int64{v}) }
func NewScalarU8(v uint8) *Tensor    { return NewU8(nil, []uint8{v}) }

func (t *Tensor) Numel() int { return shapeNumel(t.Shape) }

func (t *Tensor) IsScalar() bool {
	return t.Numel() == 1
}

// Node is a parsed ONNX graph node.
type Node struct {
	OpType string
	Name   string
	Input  []string
	Output []string
	Attrs  map[string]*Attr
}

type Attr struct {
	name   string
	Type   int32
	F      float32
	I      int64
	S      string
	T      *Tensor
	Floats []float32
	Ints   []int64
}

func (n *Node) attrInt(name string, def int64) int64 {
	if a, ok := n.Attrs[name]; ok {
		return a.I
	}
	return def
}

func (n *Node) attrInts(name string) []int64 {
	if a, ok := n.Attrs[name]; ok {
		return a.Ints
	}
	return nil
}

// Program is a parsed, immutable ONNX graph with folded constants/initializers.
type Program struct {
	Nodes       []*Node
	Consts      map[string]*Tensor
	InputNames  []string
	OutputNames []string
	ConstUseCnt map[string]int
}

// LoadProgram reads and parses an ONNX model from disk.
func LoadProgram(path string) (*Program, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read onnx model: %w", err)
	}
	g, err := parseGraphFromModel(raw)
	if err != nil {
		return nil, err
	}
	p := &Program{
		Consts:      make(map[string]*Tensor),
		InputNames:  g.Inputs,
		OutputNames: g.Outputs,
		ConstUseCnt: make(map[string]int),
	}
	for _, t := range g.Initializers {
		if t.name == "" {
			continue
		}
		p.Consts[t.name] = t
	}
	var nodes []*Node
	for _, n := range g.Nodes {
		if n.OpType == "Constant" {
			a := n.Attrs["value"]
			if a == nil || a.T == nil {
				return nil, fmt.Errorf("constant node %q missing tensor value", n.Name)
			}
			if len(n.Output) != 1 {
				return nil, fmt.Errorf("constant node %q has %d outputs", n.Name, len(n.Output))
			}
			p.Consts[n.Output[0]] = a.T
			continue
		}
		nodes = append(nodes, n)
	}
	p.Nodes = nodes
	// Pre-transpose constant MatMulInteger int8 weights once at load time.
	transposed := make(map[*Tensor]bool)
	for _, n := range nodes {
		if n.OpType != "MatMulInteger" || len(n.Input) < 2 {
			continue
		}
		b, ok := p.Consts[n.Input[1]]
		if !ok || b == nil || b.DType != Int8 || len(b.Shape) != 2 || transposed[b] {
			continue
		}
		K, N := b.Shape[0], b.Shape[1]
		bt := make([]int8, K*N)
		for k := 0; k < K; k++ {
			row := b.I8[k*N : (k+1)*N]
			for j := 0; j < N; j++ {
				bt[j*K+k] = row[j]
			}
		}
		b.bTransposed = bt
		transposed[b] = true
	}
	for _, n := range nodes {
		for _, in := range n.Input {
			if in == "" {
				continue
			}
			if _, isConst := p.Consts[in]; !isConst {
				p.ConstUseCnt[in]++
			}
		}
	}
	return p, nil
}

// ---- minimal protobuf wire decoder ----

type pbReader struct {
	b []byte
	i int
}

func (r *pbReader) done() bool { return r.i >= len(r.b) }

func (r *pbReader) varint() (uint64, error) {
	var v uint64
	var shift uint
	for {
		if r.i >= len(r.b) {
			return 0, fmt.Errorf("protobuf: unexpected EOF in varint")
		}
		c := r.b[r.i]
		r.i++
		if shift >= 64 {
			return 0, fmt.Errorf("protobuf: varint overflow")
		}
		v |= uint64(c&0x7f) << shift
		if c < 0x80 {
			return v, nil
		}
		shift += 7
	}
}

func (r *pbReader) bytes() ([]byte, error) {
	n, err := r.varint()
	if err != nil {
		return nil, err
	}
	if n > uint64(len(r.b)-r.i) {
		return nil, fmt.Errorf("protobuf: length-delimited field out of bounds")
	}
	out := r.b[r.i : r.i+int(n)]
	r.i += int(n)
	return out, nil
}

func (r *pbReader) fixed32() (uint32, error) {
	if r.i+4 > len(r.b) {
		return 0, fmt.Errorf("protobuf: unexpected EOF in fixed32")
	}
	v := binary.LittleEndian.Uint32(r.b[r.i : r.i+4])
	r.i += 4
	return v, nil
}

func (r *pbReader) fixed64() (uint64, error) {
	if r.i+8 > len(r.b) {
		return 0, fmt.Errorf("protobuf: unexpected EOF in fixed64")
	}
	v := binary.LittleEndian.Uint64(r.b[r.i : r.i+8])
	r.i += 8
	return v, nil
}

func (r *pbReader) skip(wire int) error {
	switch wire {
	case 0:
		_, err := r.varint()
		return err
	case 1:
		_, err := r.fixed64()
		return err
	case 2:
		_, err := r.bytes()
		return err
	case 5:
		_, err := r.fixed32()
		return err
	default:
		return fmt.Errorf("protobuf: unsupported wire type %d", wire)
	}
}

func parseGraphFromModel(b []byte) (*graphProto, error) {
	r := &pbReader{b: b}
	var g *graphProto
	for !r.done() {
		tag, err := r.varint()
		if err != nil {
			return nil, err
		}
		field, wire := int(tag>>3), int(tag&7)
		if field == 7 && wire == 2 {
			gb, err := r.bytes()
			if err != nil {
				return nil, err
			}
			g, err = parseGraph(gb)
			if err != nil {
				return nil, err
			}
			continue
		}
		if err := r.skip(wire); err != nil {
			return nil, err
		}
	}
	if g == nil {
		return nil, fmt.Errorf("onnx: graph field missing")
	}
	return g, nil
}

type graphProto struct {
	Nodes        []*Node
	Initializers []*Tensor
	Inputs       []string
	Outputs      []string
}

func parseGraph(b []byte) (*graphProto, error) {
	r := &pbReader{b: b}
	g := &graphProto{}
	for !r.done() {
		tag, err := r.varint()
		if err != nil {
			return nil, err
		}
		field, wire := int(tag>>3), int(tag&7)
		if wire != 2 {
			if err := r.skip(wire); err != nil {
				return nil, err
			}
			continue
		}
		sub, err := r.bytes()
		if err != nil {
			return nil, err
		}
		switch field {
		case 1:
			n, err := parseNode(sub)
			if err != nil {
				return nil, err
			}
			g.Nodes = append(g.Nodes, n)
		case 5:
			t, err := parseTensor(sub)
			if err != nil {
				return nil, err
			}
			g.Initializers = append(g.Initializers, t)
		case 11:
			name, err := parseValueInfoName(sub)
			if err != nil {
				return nil, err
			}
			if name != "" {
				g.Inputs = append(g.Inputs, name)
			}
		case 12:
			name, err := parseValueInfoName(sub)
			if err != nil {
				return nil, err
			}
			if name != "" {
				g.Outputs = append(g.Outputs, name)
			}
		}
	}
	return g, nil
}

func parseValueInfoName(b []byte) (string, error) {
	r := &pbReader{b: b}
	var name string
	for !r.done() {
		tag, err := r.varint()
		if err != nil {
			return "", err
		}
		field, wire := int(tag>>3), int(tag&7)
		if field == 1 && wire == 2 {
			v, err := r.bytes()
			if err != nil {
				return "", err
			}
			name = string(v)
			continue
		}
		if err := r.skip(wire); err != nil {
			return "", err
		}
	}
	return name, nil
}

func parseNode(b []byte) (*Node, error) {
	r := &pbReader{b: b}
	n := &Node{Attrs: make(map[string]*Attr)}
	for !r.done() {
		tag, err := r.varint()
		if err != nil {
			return nil, err
		}
		field, wire := int(tag>>3), int(tag&7)
		if wire == 2 {
			v, err := r.bytes()
			if err != nil {
				return nil, err
			}
			switch field {
			case 1:
				n.Input = append(n.Input, string(v))
			case 2:
				n.Output = append(n.Output, string(v))
			case 3:
				n.Name = string(v)
			case 4:
				n.OpType = string(v)
			case 5:
				a, err := parseAttr(v)
				if err != nil {
					return nil, err
				}
				n.Attrs[a.name] = a
			}
			continue
		}
		if err := r.skip(wire); err != nil {
			return nil, err
		}
	}
	return n, nil
}

func parseAttr(b []byte) (*Attr, error) {
	r := &pbReader{b: b}
	a := &Attr{}
	var name string
	for !r.done() {
		tag, err := r.varint()
		if err != nil {
			return nil, err
		}
		field, wire := int(tag>>3), int(tag&7)
		switch field {
		case 1:
			if wire == 2 {
				v, err := r.bytes()
				if err != nil {
					return nil, err
				}
				name = string(v)
			} else if err := r.skip(wire); err != nil {
				return nil, err
			}
		case 2:
			if wire == 5 {
				v, err := r.fixed32()
				if err != nil {
					return nil, err
				}
				a.F = math.Float32frombits(v)
			} else if err := r.skip(wire); err != nil {
				return nil, err
			}
		case 3:
			if wire == 0 {
				v, err := r.varint()
				if err != nil {
					return nil, err
				}
				a.I = int64(v)
			} else if err := r.skip(wire); err != nil {
				return nil, err
			}
		case 4:
			if wire == 2 {
				v, err := r.bytes()
				if err != nil {
					return nil, err
				}
				a.S = string(v)
			} else if err := r.skip(wire); err != nil {
				return nil, err
			}
		case 5:
			if wire == 2 {
				v, err := r.bytes()
				if err != nil {
					return nil, err
				}
				t, err := parseTensor(v)
				if err != nil {
					return nil, err
				}
				a.T = t
			} else if err := r.skip(wire); err != nil {
				return nil, err
			}
		case 7:
			switch wire {
			case 2:
				v, err := r.bytes()
				if err != nil {
					return nil, err
				}
				for i := 0; i+4 <= len(v); i += 4 {
					a.Floats = append(a.Floats, math.Float32frombits(binary.LittleEndian.Uint32(v[i:i+4])))
				}
			case 5:
				v, err := r.fixed32()
				if err != nil {
					return nil, err
				}
				a.Floats = append(a.Floats, math.Float32frombits(v))
			default:
				if err := r.skip(wire); err != nil {
					return nil, err
				}
			}
		case 8:
			switch wire {
			case 2:
				v, err := r.bytes()
				if err != nil {
					return nil, err
				}
				rr := &pbReader{b: v}
				for !rr.done() {
					x, err := rr.varint()
					if err != nil {
						return nil, err
					}
					a.Ints = append(a.Ints, int64(x))
				}
			case 0:
				v, err := r.varint()
				if err != nil {
					return nil, err
				}
				a.Ints = append(a.Ints, int64(v))
			default:
				if err := r.skip(wire); err != nil {
					return nil, err
				}
			}
		case 20:
			if wire == 0 {
				v, err := r.varint()
				if err != nil {
					return nil, err
				}
				a.Type = int32(v)
			} else if err := r.skip(wire); err != nil {
				return nil, err
			}
		default:
			if err := r.skip(wire); err != nil {
				return nil, err
			}
		}
	}
	a.name = name
	return a, nil
}

type tensorProto struct {
	dims       []int
	dataType   DType
	name       string
	rawData    []byte
	floatData  []float32
	int32Data  []int32
	int64Data  []int64
	doubleData []float64
	uint64Data []uint64

	hasRaw bool
}

func parseTensorProto(b []byte) (*tensorProto, error) {
	r := &pbReader{b: b}
	tp := &tensorProto{}
	for !r.done() {
		tag, err := r.varint()
		if err != nil {
			return nil, err
		}
		field, wire := int(tag>>3), int(tag&7)
		switch field {
		case 1: // dims
			if wire == 2 {
				v, err := r.bytes()
				if err != nil {
					return nil, err
				}
				rr := &pbReader{b: v}
				for !rr.done() {
					x, err := rr.varint()
					if err != nil {
						return nil, err
					}
					tp.dims = append(tp.dims, int(int64(x)))
				}
			} else if wire == 0 {
				x, err := r.varint()
				if err != nil {
					return nil, err
				}
				tp.dims = append(tp.dims, int(int64(x)))
			} else if err := r.skip(wire); err != nil {
				return nil, err
			}
		case 2:
			if wire == 0 {
				x, err := r.varint()
				if err != nil {
					return nil, err
				}
				tp.dataType = DType(x)
			} else if err := r.skip(wire); err != nil {
				return nil, err
			}
		case 4: // float_data
			if wire == 2 {
				v, err := r.bytes()
				if err != nil {
					return nil, err
				}
				for i := 0; i+4 <= len(v); i += 4 {
					tp.floatData = append(tp.floatData, math.Float32frombits(binary.LittleEndian.Uint32(v[i:i+4])))
				}
			} else if wire == 5 {
				v, err := r.fixed32()
				if err != nil {
					return nil, err
				}
				tp.floatData = append(tp.floatData, math.Float32frombits(v))
			} else if err := r.skip(wire); err != nil {
				return nil, err
			}
		case 5: // int32_data
			if wire == 2 {
				v, err := r.bytes()
				if err != nil {
					return nil, err
				}
				rr := &pbReader{b: v}
				for !rr.done() {
					x, err := rr.varint()
					if err != nil {
						return nil, err
					}
					tp.int32Data = append(tp.int32Data, int32(x))
				}
			} else if wire == 0 {
				x, err := r.varint()
				if err != nil {
					return nil, err
				}
				tp.int32Data = append(tp.int32Data, int32(x))
			} else if err := r.skip(wire); err != nil {
				return nil, err
			}
		case 7: // int64_data
			if wire == 2 {
				v, err := r.bytes()
				if err != nil {
					return nil, err
				}
				rr := &pbReader{b: v}
				for !rr.done() {
					x, err := rr.varint()
					if err != nil {
						return nil, err
					}
					tp.int64Data = append(tp.int64Data, int64(x))
				}
			} else if wire == 0 {
				x, err := r.varint()
				if err != nil {
					return nil, err
				}
				tp.int64Data = append(tp.int64Data, int64(x))
			} else if err := r.skip(wire); err != nil {
				return nil, err
			}
		case 8:
			if wire == 2 {
				v, err := r.bytes()
				if err != nil {
					return nil, err
				}
				tp.name = string(v)
			} else if err := r.skip(wire); err != nil {
				return nil, err
			}
		case 9:
			if wire == 2 {
				v, err := r.bytes()
				if err != nil {
					return nil, err
				}
				tp.rawData = v
				tp.hasRaw = true
			} else if err := r.skip(wire); err != nil {
				return nil, err
			}
		case 10: // double_data
			if wire == 2 {
				v, err := r.bytes()
				if err != nil {
					return nil, err
				}
				for i := 0; i+8 <= len(v); i += 8 {
					tp.doubleData = append(tp.doubleData, math.Float64frombits(binary.LittleEndian.Uint64(v[i:i+8])))
				}
			} else if wire == 1 {
				v, err := r.fixed64()
				if err != nil {
					return nil, err
				}
				tp.doubleData = append(tp.doubleData, math.Float64frombits(v))
			} else if err := r.skip(wire); err != nil {
				return nil, err
			}
		case 11: // uint64_data
			if wire == 2 {
				v, err := r.bytes()
				if err != nil {
					return nil, err
				}
				rr := &pbReader{b: v}
				for !rr.done() {
					x, err := rr.varint()
					if err != nil {
						return nil, err
					}
					tp.uint64Data = append(tp.uint64Data, x)
				}
			} else if wire == 0 {
				x, err := r.varint()
				if err != nil {
					return nil, err
				}
				tp.uint64Data = append(tp.uint64Data, x)
			} else if err := r.skip(wire); err != nil {
				return nil, err
			}
		default:
			if err := r.skip(wire); err != nil {
				return nil, err
			}
		}
	}
	return tp, nil
}

func parseTensor(b []byte) (*Tensor, error) {
	tp, err := parseTensorProto(b)
	if err != nil {
		return nil, err
	}
	n := shapeNumel(tp.dims)
	t := &Tensor{name: tp.name, Shape: cloneShape(tp.dims), DType: tp.dataType}
	switch tp.dataType {
	case Float32:
		out := make([]float32, n)
		if tp.hasRaw && len(tp.rawData) > 0 {
			if len(tp.rawData) < n*4 {
				return nil, fmt.Errorf("tensor %q: raw float data too short (%d < %d)", tp.name, len(tp.rawData), n*4)
			}
			for i := 0; i < n; i++ {
				out[i] = math.Float32frombits(binary.LittleEndian.Uint32(tp.rawData[i*4 : i*4+4]))
			}
		} else if len(tp.floatData) >= n {
			copy(out, tp.floatData[:n])
		} else if len(tp.doubleData) >= n {
			for i := 0; i < n; i++ {
				out[i] = float32(tp.doubleData[i])
			}
		} else {
			return nil, fmt.Errorf("tensor %q: missing float data (need %d)", tp.name, n)
		}
		t.F32 = out
	case Uint8:
		out := make([]uint8, n)
		if tp.hasRaw && len(tp.rawData) > 0 {
			if len(tp.rawData) < n {
				return nil, fmt.Errorf("tensor %q: raw uint8 data too short", tp.name)
			}
			copy(out, tp.rawData[:n])
		} else if len(tp.int32Data) >= n {
			for i := 0; i < n; i++ {
				out[i] = uint8(tp.int32Data[i])
			}
		} else if len(tp.int64Data) >= n {
			for i := 0; i < n; i++ {
				out[i] = uint8(tp.int64Data[i])
			}
		} else {
			return nil, fmt.Errorf("tensor %q: missing uint8 data", tp.name)
		}
		t.U8 = out
	case Int8:
		out := make([]int8, n)
		if tp.hasRaw && len(tp.rawData) > 0 {
			if len(tp.rawData) < n {
				return nil, fmt.Errorf("tensor %q: raw int8 data too short", tp.name)
			}
			for i := 0; i < n; i++ {
				out[i] = int8(tp.rawData[i])
			}
		} else if len(tp.int32Data) >= n {
			for i := 0; i < n; i++ {
				out[i] = int8(tp.int32Data[i])
			}
		} else {
			return nil, fmt.Errorf("tensor %q: missing int8 data", tp.name)
		}
		t.I8 = out
	case Int32:
		out := make([]int32, n)
		if tp.hasRaw && len(tp.rawData) > 0 {
			if len(tp.rawData) < n*4 {
				return nil, fmt.Errorf("tensor %q: raw int32 data too short", tp.name)
			}
			for i := 0; i < n; i++ {
				out[i] = int32(binary.LittleEndian.Uint32(tp.rawData[i*4 : i*4+4]))
			}
		} else if len(tp.int32Data) >= n {
			copy(out, tp.int32Data[:n])
		} else {
			return nil, fmt.Errorf("tensor %q: missing int32 data", tp.name)
		}
		t.I32 = out
	case Int64:
		out := make([]int64, n)
		if tp.hasRaw && len(tp.rawData) > 0 {
			if len(tp.rawData) < n*8 {
				return nil, fmt.Errorf("tensor %q: raw int64 data too short", tp.name)
			}
			for i := 0; i < n; i++ {
				out[i] = int64(binary.LittleEndian.Uint64(tp.rawData[i*8 : i*8+8]))
			}
		} else if len(tp.int64Data) >= n {
			copy(out, tp.int64Data[:n])
		} else if len(tp.int32Data) >= n {
			for i := 0; i < n; i++ {
				out[i] = int64(tp.int32Data[i])
			}
		} else {
			return nil, fmt.Errorf("tensor %q: missing int64 data", tp.name)
		}
		t.I64 = out
	case Bool:
		out := make([]bool, n)
		if tp.hasRaw && len(tp.rawData) > 0 {
			for i := 0; i < n && i < len(tp.rawData); i++ {
				out[i] = tp.rawData[i] != 0
			}
		} else if len(tp.int32Data) >= n {
			for i := 0; i < n; i++ {
				out[i] = tp.int32Data[i] != 0
			}
		}
		t.B = out
	default:
		return nil, fmt.Errorf("tensor %q: unsupported data type %d", tp.name, tp.dataType)
	}
	return t, nil
}

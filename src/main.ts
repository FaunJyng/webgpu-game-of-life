async function main() {
	// =================
	// === Initilize ===
	// =================
	let gpu: GPU | undefined = navigator.gpu;
	if (!gpu) throw new Error('WebGPU is not supported in this browser.');

	let adapter: GPUAdapter | null = await gpu.requestAdapter();
	if (!adapter) throw new Error('No WebGPU adapters found.');

	let device: GPUDevice | null = await adapter.requestDevice();
	device.lost.then((info) => {
		console.error(`WebGPU device was lost: ${info.message}`);
		device = null;
		// Many causes for lost devices are transient, so applications should try getting a
		// 		new device once a previous one has been lost unless the loss was caused by
		// 		the application intentionally destroying the device.
		if (info.reason != 'destroyed') {
			main();
		}
	});

	const canvas: HTMLCanvasElement | null = document.querySelector('canvas');
	if (!canvas) throw new Error('Found no canvas.');
	const canvasContext: GPUCanvasContext = canvas.getContext('webgpu')!;
	const canvasFormat: GPUTextureFormat = gpu.getPreferredCanvasFormat();
	canvasContext.configure({
		device: device,
		format: canvasFormat,
	});

	// ======================
	// === Configurations ===
	// ======================
	const GRID_SIZE: number = Math.pow(2, 8);
	const UPDATE_INTERVAL = 60;
	let step = 0;
	const WORKGROUP_SIZE = 8;

	// ============================================
	// === Vertex Data In Javscript Typed Array ===
	// ============================================
	// = Set Up Vertex Buffer
	// prettier-ignore
	const cellVerticesData = new Float32Array([ // 32 bits = 4 bytes
		//     X,    Y
		-0.8, -0.8, // Triangle 1 (Blue)
		 0.8, -0.8,
		 0.8,  0.8,

		-0.8, -0.8, // Triangle 2 (Red)
		 0.8,  0.8,
		-0.8,  0.8,
	]);
	const cellVertexBuffer: GPUBuffer = device.createBuffer({
		label: 'Cell vertices',
		size: cellVerticesData.byteLength,
		usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
	});
	device.queue.writeBuffer(
		cellVertexBuffer,
		/*bufferOffset=*/ 0,
		cellVerticesData
	);

	// = Describe Vertex Buffer
	const cellVertexBufferLayout: GPUVertexBufferLayout = {
		// Each vertex input data for vertex shader is load by chunk of 8 bytes
		// 		That chunk is called a 'stride'
		arrayStride: 8,
		attributes: [
			{
				shaderLocation: 0,
				// In this stride, it layouted as 2 32 bits float number
				format: 'float32x2',
				offset: 0,
			},
		],
	};

	// =================================================================
	// === Uniform buffer to store information about the grid's size ====
	// =================================================================
	// prettier-ignore
	const gridUniformArray = new Float32Array([
	//	Width	 , Height	
		GRID_SIZE, GRID_SIZE
	])
	const gridUniformBuffer = device.createBuffer({
		label: 'Grid uniforms',
		size: gridUniformArray.byteLength,
		usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
	});
	device.queue.writeBuffer(gridUniformBuffer, 0, gridUniformArray);

	// ================================================================
	// === Storage bufer to store the each cell's state in the grid ===
	// ================================================================
	const cellStateArray = new Uint32Array(GRID_SIZE * GRID_SIZE);
	const cellStateStorage = [
		device.createBuffer({
			label: 'Cell State A',
			size: cellStateArray.byteLength,
			usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
		}),
		device.createBuffer({
			label: 'Cell State B',
			size: cellStateArray.byteLength,
			usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
		}),
	];
	for (let i = 0; i < cellStateArray.length; ++i) {
		cellStateArray[i] = Math.random() > 0.6 ? 1 : 0;
	}
	device.queue.writeBuffer(cellStateStorage[0], 0, cellStateArray);
	for (let i = 0; i < cellStateArray.length; i++) {
		cellStateArray[i] = i % 2;
	}
	device.queue.writeBuffer(cellStateStorage[1], 0, cellStateArray);

	// =======================================================
	// === Shader module (main vertex and fragment shader) ===
	// =======================================================
	const cellShaderModule: GPUShaderModule = device.createShaderModule({
		label: 'Cell shader module',
		code: /* wgsl */ `
			@group(0) @binding(0) var<uniform> grid: vec2f;
			@group(0) @binding(1) var<storage> cellState: array<u32>;

			@vertex fn vertexMain(
				@location(0) pos: vec2f,
				@builtin(instance_index) instance: u32
			) -> @builtin(position) vec4f {
				let i = f32(instance);
  				let cell = vec2f(i % grid.x, floor(i / grid.y));
				let state = f32(cellState[instance]); // New line!

				let cellOffset = cell / grid * 2; 
				let gridPos = (pos * state + 1) / grid - 1 + cellOffset;

				return vec4f(gridPos, 0, 1); // X, Y, Z, W
			}

			@fragment fn fragmentMain(

			) -> @location(0) vec4f { // '@location' map to 'colorAttachment' indexes
				return vec4f(0.2, 0.2, 0.2, 1);
			}
		`,
	});

	// ======================================
	// === Shader Module (compute shader) ===
	// ======================================

	const simulationShaderModule = device.createShaderModule({
		label: 'Game of Life simulation shader',
		code: /* wgsl */ `
			@group(0) @binding(0) var<uniform> grid: vec2f;
			@group(0) @binding(1) var<storage> cellStateIn: array<u32>;
			@group(0) @binding(2) var<storage, read_write> cellStateOut: array<u32>;

			fn cellIndex(cell: vec2u) -> u32 {
				return (cell.x % u32(grid.x)) 
					 + (cell.y % u32(grid.y)) * u32(grid.x);
			}

			fn cellActive(x: u32, y: u32) -> u32 {
				return cellStateIn[cellIndex(vec2(x, y))];
			}

			@compute 
			@workgroup_size(${WORKGROUP_SIZE}, ${WORKGROUP_SIZE})
			fn computeMain(@builtin(global_invocation_id) cell: vec3u) {
				let numActiveNeighbors = cellActive(cell.x + 1, cell.y + 1)
					 + cellActive(cell.x + 1, cell.y    )
					 + cellActive(cell.x + 1, cell.y - 1)
					 + cellActive(cell.x    , cell.y - 1)
					 + cellActive(cell.x    , cell.y + 1)
					 + cellActive(cell.x - 1, cell.y - 1)
					 + cellActive(cell.x - 1, cell.y    )
					 + cellActive(cell.x - 1, cell.y + 1);
				let i = cellIndex(cell.xy);
				switch numActiveNeighbors {
					case 2: { // Active cells with 2 neighbors stay active.
						cellStateOut[i] = cellStateIn[i];
					}
					case 3: { // Cells with 3 neighbors become or stay active.
						cellStateOut[i] = 1;
					}
					default: { // Cells with < 2 or > 3 neighbors become inactive.
						cellStateOut[i] = 0;
					}
				}
			}
		`,
	});

	// ===================
	// === Bind groups ===
	// ===================
	const bindGroupLayout = device.createBindGroupLayout({
		label: 'Cell Bind Group Layout',
		entries: [
			{
				binding: 0,
				visibility: GPUShaderStage.VERTEX | GPUShaderStage.COMPUTE,
				buffer: {
					type: 'uniform',
				}, // Grid uniform buffer
			},
			{
				binding: 1,
				visibility: GPUShaderStage.VERTEX | GPUShaderStage.COMPUTE,
				buffer: {
					type: 'read-only-storage', // Cell state input buffer
				},
			},
			{
				binding: 2,
				visibility: GPUShaderStage.COMPUTE,
				buffer: {
					type: 'storage', // Cell state output buffer
				},
			},
		],
	});

	const bindGroups: GPUBindGroup[] = [
		device.createBindGroup({
			label: 'Cell renderer bind group A',
			layout: bindGroupLayout,
			entries: [
				{
					binding: 0,
					resource: { buffer: gridUniformBuffer },
				},
				{
					binding: 1,
					resource: { buffer: cellStateStorage[0] },
				},
				{
					binding: 2,
					resource: { buffer: cellStateStorage[1] },
				},
			],
		}),
		device.createBindGroup({
			label: 'Cell renderer bind group B',
			layout: bindGroupLayout,
			entries: [
				{
					binding: 0,
					resource: { buffer: gridUniformBuffer },
				},
				{
					binding: 1,
					resource: { buffer: cellStateStorage[1] },
				},
				{
					binding: 2,
					resource: { buffer: cellStateStorage[0] },
				},
			],
		}),
	];

	// =================
	// === Pipelines ===
	// =================
	const cellPipelineLayout: GPUPipelineLayout = device.createPipelineLayout({
		label: 'Cell Pipeline Layout',
		bindGroupLayouts: [bindGroupLayout],
	});

	// = Render pipelines
	const cellPipelineDescriptor: GPURenderPipelineDescriptor = {
		label: 'Cell render pipeline',
		layout: cellPipelineLayout,
		vertex: {
			module: cellShaderModule,
			entryPoint: 'vertexMain',
			buffers: [
				cellVertexBufferLayout, // slot 0 in "setVertexBuffer()" in render pass
			],
		},
		fragment: {
			module: cellShaderModule,
			entryPoint: 'fragmentMain',
			targets: [
				{
					format: canvasFormat,
				},
			],
		},
	};
	const cellPipeline = device.createRenderPipeline(cellPipelineDescriptor);

	// = Compute Pipeline
	const simulationPipelineDescriptor: GPUComputePipelineDescriptor = {
		label: 'Simulation pipeline',
		layout: cellPipelineLayout,
		compute: {
			module: simulationShaderModule,
			entryPoint: 'computeMain',
		},
	};
	const simulationPipeline = device.createComputePipeline(
		simulationPipelineDescriptor
	);

	// =============================
	// === Encoder & Render Pass ===
	// =============================

	function updateGrid() {
		if (!device)
			throw new Error("Device error inside 'updateGrid function'");

		const encoder = device.createCommandEncoder();

		// Start a compute pass
		const computePass = encoder.beginComputePass();
		computePass.setPipeline(simulationPipeline);
		computePass.setBindGroup(0, bindGroups[step % 2]);
		const workgroupCount = Math.ceil(GRID_SIZE / WORKGROUP_SIZE);
		computePass.dispatchWorkgroups(workgroupCount, workgroupCount);
		computePass.end();

		step++;

		// Start a render pass
		const renderPassDescriptor: GPURenderPassDescriptor = {
			colorAttachments: [
				{
					view: canvasContext.getCurrentTexture().createView(),
					loadOp: 'clear',
					clearValue: { r: 0.95, g: 0.95, b: 0.95, a: 1 },
					storeOp: 'store',
				},
			],
		};
		const renderPass = encoder.beginRenderPass(renderPassDescriptor);
		// Draw the grid
		renderPass.setPipeline(cellPipeline);
		renderPass.setVertexBuffer(0, cellVertexBuffer);
		renderPass.setBindGroup(0, bindGroups[step % 2]);
		renderPass.draw(cellVerticesData.length / 2, GRID_SIZE * GRID_SIZE); // 6 vertices
		renderPass.end();

		// Submit commands
		device.queue.submit([encoder.finish()]);
	}

	setInterval(updateGrid, UPDATE_INTERVAL);
}

main();

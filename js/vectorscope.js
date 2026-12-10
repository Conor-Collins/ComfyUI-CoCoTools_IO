import { app } from "../../../scripts/app.js";

const CANVAS_SIZE = 400;
const CENTER = CANVAS_SIZE / 2;
const RADIUS = 180;
// Dots are drawn at their true position up to this far from the canvas edge.
const EDGE = 4;

// The scope position at the centre of the canvas, and the canvas pixels per unit.
const LAYOUTS = {
    // The circle is at 0.5. RGB from 0 to 1 gives Cb and Cr from -0.5 to 0.5: pure green and magenta
    // are outside the circle, but on the canvas.
    "YCbCr": { x: 0, y: 0, scale: 2 * RADIUS },
    // The circle is at saturation 1.
    "HSV": { x: 0, y: 0, scale: RADIUS },
    // Fits x from 0 to 0.8 and y from 0 to 0.9, which is every colour the eye can see.
    "CIE xy": { x: 0.4, y: 0.45, scale: 400 },
};

const COLORS = {
    bg: "#1a1a1a",
    graticule: "#333333",
    graticuleLabel: "#666666",
    text: "#cccccc",
    textDim: "#888888",
    dot: "rgba(255,255,255,0.05)",
    outOfRange: "rgba(255,80,30,0.6)",
    skinTone: "rgba(255,180,100,0.6)",
    btnActive: "#4a4a4a",
    btnInactive: "#2a2a2a",
    borderActive: "#888",
    borderInactive: "#555",
};

const TARGET_COLORS = {
    R: "#ff4444",
    Y: "#ffff44",
    G: "#44ff44",
    C: "#44ffff",
    B: "#4444ff",
    M: "#ff44ff",
};

function toCanvas([x, y], colorModel) {
    const layout = LAYOUTS[colorModel];
    return [CENTER + (x - layout.x) * layout.scale, CENTER - (y - layout.y) * layout.scale];
}

// Where the line from the canvas point `from` through `to` crosses the edge of the dot area,
// or null when `to` is inside that area.
function edgePoint(from, to) {
    let fraction = 1;
    for (const axis of [0, 1]) {
        if (Math.abs(to[axis] - CENTER) > CENTER - EDGE) {
            const limit = to[axis] < CENTER ? EDGE : CANVAS_SIZE - EDGE;
            fraction = Math.min(fraction, (limit - from[axis]) / (to[axis] - from[axis]));
        }
    }
    return fraction < 1 ? from.map((start, axis) => start + (to[axis] - start) * fraction) : null;
}

function drawGraticule(ctx) {
    ctx.strokeStyle = COLORS.graticule;
    ctx.lineWidth = 0.5;

    ctx.beginPath();
    ctx.arc(CENTER, CENTER, RADIUS, 0, Math.PI * 2);
    ctx.stroke();

    for (const frac of [0.25, 0.5, 0.75]) {
        ctx.beginPath();
        ctx.arc(CENTER, CENTER, RADIUS * frac, 0, Math.PI * 2);
        ctx.stroke();
    }

    ctx.beginPath();
    ctx.moveTo(CENTER - RADIUS, CENTER);
    ctx.lineTo(CENTER + RADIUS, CENTER);
    ctx.moveTo(CENTER, CENTER - RADIUS);
    ctx.lineTo(CENTER, CENTER + RADIUS);
    ctx.stroke();
}

function drawCIExyGrid(ctx) {
    const colorModel = "CIE xy";
    ctx.strokeStyle = COLORS.graticule;
    ctx.lineWidth = 0.5;
    ctx.fillStyle = COLORS.graticuleLabel;
    ctx.font = "9px monospace";
    ctx.textBaseline = "middle";

    const drawLine = function (tenths, from, to, labelX, labelY) {
        ctx.beginPath();
        ctx.moveTo(...toCanvas(from, colorModel));
        ctx.lineTo(...toCanvas(to, colorModel));
        ctx.stroke();
        if (tenths % 2 === 0) {
            const [x, y] = toCanvas(from, colorModel);
            ctx.fillText((tenths / 10).toFixed(1), x + labelX, y + labelY);
        }
    };
    ctx.textAlign = "center";
    for (let i = 0; i <= 8; i++) drawLine(i, [i / 10, 0], [i / 10, 0.9], 0, 8);
    ctx.textAlign = "right";
    for (let i = 0; i <= 9; i++) drawLine(i, [0, i / 10], [0.8, i / 10], -4, 0);
}

function drawYCbCrTargets(ctx, guides) {
    for (const [name, color] of Object.entries(TARGET_COLORS)) {
        const [x, y] = toCanvas(guides[name], "YCbCr");

        ctx.strokeStyle = color;
        ctx.lineWidth = 1.5;
        ctx.strokeRect(x - 4, y - 4, 8, 8);

        ctx.fillStyle = color;
        ctx.font = "10px monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        const distance = Math.hypot(x - CENTER, y - CENTER);
        const label = (distance + 14) / distance;
        ctx.fillText(name, CENTER + (x - CENTER) * label, CENTER + (y - CENTER) * label);
    }
}

function drawSkinToneLine(ctx, guides) {
    const [x, y] = toCanvas(guides.Skin, "YCbCr");
    const distance = Math.hypot(x - CENTER, y - CENTER);
    const dirX = (x - CENTER) / distance;
    const dirY = (y - CENTER) / distance;

    ctx.strokeStyle = COLORS.skinTone;
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(CENTER, CENTER);
    ctx.lineTo(CENTER + dirX * RADIUS, CENTER + dirY * RADIUS);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = COLORS.skinTone;
    ctx.font = "9px monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("Skin", CENTER + dirX * (RADIUS + 12), CENTER + dirY * (RADIUS + 12));
}

function drawHSVHueRing(ctx) {
    for (let deg = 0; deg < 360; deg++) {
        const startRad = -(deg * Math.PI) / 180;
        const endRad = -((deg + 2) * Math.PI) / 180;

        ctx.strokeStyle = "hsl(" + deg + ", 100%, 50%)";
        ctx.lineWidth = 4;
        ctx.beginPath();
        ctx.arc(CENTER, CENTER, RADIUS + 6, startRad, endRad, true);
        ctx.stroke();
    }
}

function drawCIExyOverlays(ctx, data) {
    const [red, green, blue] = ["R", "G", "B"].map((name) => toCanvas(data.guides[name], "CIE xy"));
    const white = toCanvas(data.neutral, "CIE xy");

    ctx.strokeStyle = "rgba(255,255,255,0.4)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(...red);
    ctx.lineTo(...green);
    ctx.lineTo(...blue);
    ctx.closePath();
    ctx.stroke();

    ctx.fillStyle = "rgba(255,255,255,0.6)";
    ctx.font = "10px monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("R", red[0] + 10, red[1]);
    ctx.fillText("G", green[0], green[1] - 10);
    ctx.fillText("B", blue[0] - 10, blue[1]);

    ctx.strokeStyle = "rgba(255,255,255,0.6)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(white[0] - 4, white[1]);
    ctx.lineTo(white[0] + 4, white[1]);
    ctx.moveTo(white[0], white[1] - 4);
    ctx.lineTo(white[0], white[1] + 4);
    ctx.stroke();
    ctx.fillText("D65", white[0] + 16, white[1] - 8);
}

// Draw every point, and return how many are out of range: those are larger orange marks on the
// edge of the canvas, in their direction from neutral.
function drawDots(ctx, data) {
    const neutral = toCanvas(data.neutral, data.color_model);
    const outOfRange = [];

    ctx.fillStyle = COLORS.dot;
    for (let i = 0; i < data.x_coords.length; i++) {
        const point = toCanvas([data.x_coords[i], data.y_coords[i]], data.color_model);
        const edge = edgePoint(neutral, point);
        if (edge) outOfRange.push(edge);
        else ctx.fillRect(point[0] - 0.5, point[1] - 0.5, 1, 1);
    }

    ctx.fillStyle = COLORS.outOfRange;
    for (const [x, y] of outOfRange) ctx.fillRect(x - 3, y - 3, 6, 6);
    return outOfRange.length;
}

// Returns how many points are out of range.
function drawVectorscope(canvas, data, showGuides, showSkin) {
    const ctx = canvas.getContext("2d");

    ctx.fillStyle = COLORS.bg;
    ctx.fillRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);

    if (!data) {
        drawMessage(ctx, "No vectorscope data");
        return 0;
    }

    const colorModel = data.color_model;

    if (colorModel === "CIE xy") {
        drawCIExyGrid(ctx);
    } else {
        drawGraticule(ctx);
    }

    if (showGuides) {
        if (colorModel === "YCbCr") {
            drawYCbCrTargets(ctx, data.guides);
        } else if (colorModel === "HSV") {
            drawHSVHueRing(ctx);
        } else if (colorModel === "CIE xy") {
            drawCIExyOverlays(ctx, data);
        }
    }

    if (showSkin && colorModel === "YCbCr") {
        drawSkinToneLine(ctx, data.guides);
    }

    if (data.point_count === 0) drawMessage(ctx, "Only NaN or infinity");
    return drawDots(ctx, data);
}

function drawMessage(ctx, text) {
    ctx.fillStyle = COLORS.textDim;
    ctx.font = "12px monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(text, CENTER, CENTER);
}

app.registerExtension({
    name: "CocoTools.Vectorscope",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "VectorscopeNode") return;

        const origOnNodeCreated = nodeType.prototype.onNodeCreated;
        const origOnExecuted = nodeType.prototype.onExecuted;

        nodeType.prototype.onNodeCreated = function () {
            const result = origOnNodeCreated?.apply(this, arguments);

            this._vectorscopeData = null;
            this._showGuides = true;
            this._showSkin = true;

            const container = document.createElement("div");
            container.style.cssText = "display:flex;flex-direction:column;align-items:center;gap:4px;padding:4px;";

            const infoBar = document.createElement("div");
            infoBar.style.cssText = "width:100%;font:10px monospace;color:#ccc;padding:0 4px;";
            infoBar.textContent = "No data";
            container.appendChild(infoBar);

            const canvas = document.createElement("canvas");
            canvas.width = CANVAS_SIZE;
            canvas.height = CANVAS_SIZE;
            canvas.style.cssText = "width:100%;border-radius:3px;";
            container.appendChild(canvas);

            const btnRow = document.createElement("div");
            btnRow.style.cssText = "display:flex;gap:3px;align-items:center;";

            const guidesBtn = document.createElement("button");
            guidesBtn.textContent = "Guides";
            guidesBtn.style.cssText = "padding:2px 6px;font:10px monospace;border:1px solid #888;background:#4a4a4a;color:#ccc;border-radius:3px;cursor:pointer;";
            guidesBtn.addEventListener("click", () => {
                this._showGuides = !this._showGuides;
                this._updateVectorscope();
            });
            btnRow.appendChild(guidesBtn);

            const skinBtn = document.createElement("button");
            skinBtn.textContent = "Skin";
            skinBtn.style.cssText = "padding:2px 6px;font:10px monospace;border:1px solid #888;background:#4a4a4a;color:#ccc;border-radius:3px;cursor:pointer;";
            skinBtn.addEventListener("click", () => {
                this._showSkin = !this._showSkin;
                this._updateVectorscope();
            });
            btnRow.appendChild(skinBtn);

            container.appendChild(btnRow);

            this._vsCanvas = canvas;
            this._vsInfoBar = infoBar;
            this._vsGuidesBtn = guidesBtn;
            this._vsSkinBtn = skinBtn;

            const widget = this.addDOMWidget("vectorscope_display", "custom", container, {
                serialize: false,
                getMinHeight: function () { return CANVAS_SIZE + 60; },
            });
            widget.computeSize = function () { return [CANVAS_SIZE, CANVAS_SIZE + 60]; };

            this._updateVectorscope = () => {
                const data = this._vectorscopeData;
                const outOfRange = drawVectorscope(this._vsCanvas, data, this._showGuides, this._showSkin);

                this._vsGuidesBtn.style.background = this._showGuides ? COLORS.btnActive : COLORS.btnInactive;
                this._vsGuidesBtn.style.borderColor = this._showGuides ? COLORS.borderActive : COLORS.borderInactive;

                const isYCbCr = data && data.color_model === "YCbCr";
                this._vsSkinBtn.style.display = isYCbCr ? "" : "none";
                this._vsSkinBtn.style.background = this._showSkin ? COLORS.btnActive : COLORS.btnInactive;
                this._vsSkinBtn.style.borderColor = this._showSkin ? COLORS.borderActive : COLORS.borderInactive;

                if (data) {
                    const info = data.image_info || {};
                    this._vsInfoBar.textContent =
                        data.color_model + "  " +
                        (info.width || "?") + "x" + (info.height || "?") + "  " +
                        (data.point_count ?? 0) + " pts" +
                        (outOfRange ? "  " + outOfRange + " out of range" : "") +
                        (data.non_finite_count ? "  " + data.non_finite_count + " px NaN/Inf" : "");
                } else {
                    this._vsInfoBar.textContent = "No data";
                }
            };

            drawVectorscope(canvas, null, true, true);

            return result;
        };

        nodeType.prototype.onExecuted = function (message) {
            if (origOnExecuted) origOnExecuted.apply(this, arguments);

            if (message && message.vectorscope_data && message.vectorscope_data.length > 0) {
                this._vectorscopeData = message.vectorscope_data[0];
                this._updateVectorscope();
            }
        };
    },
});

// Runs js/vectorscope.js or js/histogram.js outside a browser; see harness/scopes.py.
//
//     node run_scope.mjs <script> <node id>  < ui.json  > drawn.json
//
// The script gets a stand-in for ComfyUI's app and for the few page features it uses. stdin is the
// node's `ui` output, read with the browser's strict JSON.parse. stdout lists the rectangles and
// texts on the canvas, and the text of every page element.
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

const [script, nodeId] = process.argv.slice(2);
const elements = [];

function makeContext() {
    let drawn = [];
    let arc = null;
    let clip = null; // the circle that limits drawing, if the script sets one
    const record = (kind, fields) => drawn.push({ kind, ...fields });
    const methods = {
        arc: (x, y, r) => (arc = { x, y, r }),
        clip: () => (clip = arc),
        restore: () => (clip = null),
        fillRect(x, y, w, h) {
            if (w === context.canvas.width && h === context.canvas.height) drawn = []; // a new picture
            else if (!clip || Math.hypot(x + w / 2 - clip.x, y + h / 2 - clip.y) < clip.r) {
                record("fill", { x: x + w / 2, y: y + h / 2, size: w, color: this.fillStyle });
            }
        },
        strokeRect(x, y, w, h) {
            record("box", { x: x + w / 2, y: y + h / 2, size: w, color: this.strokeStyle });
        },
        fillText: (text, x, y) => record("text", { text, x, y }),
        lineTo: (x, y) => record("line", { x, y }),
    };
    const context = new Proxy({ ...methods, drawn: () => drawn }, { get: (target, key) => target[key] ?? (() => {}) });
    return context;
}

globalThis.document = {
    createElement(tag) {
        const element = {
            tag, style: {}, dataset: {}, textContent: "",
            appendChild() {}, addEventListener() {}, querySelector: () => null, querySelectorAll: () => [],
        };
        if (tag === "canvas") {
            const context = makeContext();
            context.canvas = element;
            element.getContext = () => context;
        }
        elements.push(element);
        return element;
    },
};

class Node {
    addDOMWidget() { return {}; }
}
globalThis.registerExtension = (extension) => extension.beforeRegisterNodeDef(Node, { name: nodeId });

await import(pathToFileURL(script));
const node = new Node();
node.onNodeCreated();
node.onExecuted(JSON.parse(readFileSync(0, "utf8")));

const canvas = elements.find((element) => element.tag === "canvas");
console.log(JSON.stringify({
    drawn: canvas.getContext("2d").drawn(),
    texts: elements.filter((element) => element.tag !== "canvas").map((element) => element.textContent),
}));

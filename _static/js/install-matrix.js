(() => {
  const matrix = document.getElementById("install-matrix");
  if (!matrix) return;

  const command = matrix.querySelector("#install-command");
  const copyButton = matrix.querySelector("#copy-install-command");
  const note = matrix.querySelector("#install-matrix-note");
  const extraInputs = [...matrix.querySelectorAll('input[name="extra"]')];
  const maceInput = matrix.querySelector("#extra-mace");
  const umaInput = matrix.querySelector("#extra-uma");
  const torchBackends = { none: "cpu", cu12: "cu126", cu13: "cu130" };
  const torchIndex = "https://download.pytorch.org/whl";

  function selected(name) {
    return matrix.querySelector(`input[name="${name}"]:checked`).value;
  }

  function selectedExtras() {
    return extraInputs.filter((input) => input.checked).map((input) => input.value);
  }

  function packageExtras(accelerator, extras) {
    if (accelerator !== "none" && extras.includes("uma")) {
      return extras.map((extra) => (extra === "uma" ? `uma-${accelerator}` : extra));
    }
    return accelerator === "none" ? extras : [accelerator, ...extras];
  }

  function updateConstraints(accelerator, extras) {
    const hasMace = extras.includes("mace");
    const hasUma = extras.includes("uma");

    maceInput.disabled = hasUma;
    umaInput.disabled = hasMace;

    if (hasUma) {
      note.textContent = accelerator === "none"
        ? "UMA cannot be combined with MACE."
        : `UMA uses its standalone uma-${accelerator} dependency stack and cannot be combined with MACE.`;
    } else if (umaInput.disabled) {
      note.textContent = "Clear MACE to make UMA available.";
    } else {
      note.textContent = "Choose any combination of compatible optional extras.";
    }
  }

  function updateCommand() {
    const packageManager = selected("package-manager");
    const accelerator = selected("accelerator");
    const extras = selectedExtras();
    const allExtras = packageExtras(accelerator, extras);
    const packageSpec = allExtras.length
      ? `nvalchemi-toolkit[${allExtras.join(",")}]`
      : "nvalchemi-toolkit";

    updateConstraints(accelerator, extras);
    if (packageManager === "uv") {
      command.textContent = `uv pip install --torch-backend ${torchBackends[accelerator]} '${packageSpec}'`;
      return;
    }
    if (accelerator === "none") {
      command.textContent = `pip install '${packageSpec}'`;
      return;
    }

    // Pip ranks candidates across all indexes, so Torch and TorchVision are
    // installed together from the CUDA index first and the Toolkit keeps them.
    const backend = torchBackends[accelerator];
    const [torch, vision] = extras.includes("uma")
      ? ["'torch~=2.13.0'", "'torchvision~=0.28.0'"]
      : ["torch", "torchvision"];
    command.textContent = [
      `pip install ${torch} ${vision} --index-url ${torchIndex}/${backend}`,
      `pip install '${packageSpec}'`,
    ].join("\n");
  }

  matrix.addEventListener("change", updateCommand);
  copyButton.addEventListener("click", async () => {
    await navigator.clipboard.writeText(command.textContent);
    copyButton.textContent = "Copied";
    window.setTimeout(() => {
      copyButton.textContent = "Copy";
    }, 1500);
  });

  updateCommand();
})();

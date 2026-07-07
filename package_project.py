import os
import shutil
import tarfile
import json

def package_project():
    workspace_dir = "/home/shivansh/Desktop/Antigravity /projects"
    app_data_dir = "/home/shivansh/.gemini/antigravity-ide"
    conv_id = "c58359b8-4e4a-41ca-9320-d49a6dcf0d81"
    
    bundle_dir = os.path.join(workspace_dir, "antigravity_project_bundle")
    if os.path.exists(bundle_dir):
        shutil.rmtree(bundle_dir)
    os.makedirs(bundle_dir, exist_ok=True)
    
    print("[INFO] Creating package directory structure...")
    
    # Create structure inside bundle
    ws_dest = os.path.join(bundle_dir, "workspace")
    sys_dest = os.path.join(bundle_dir, "antigravity_system")
    
    os.makedirs(ws_dest, exist_ok=True)
    os.makedirs(sys_dest, exist_ok=True)
    
    # 1. Copy workspace files (including everything/datasets)
    print("[INFO] Copying workspace files and datasets...")
    # Copy run_scaffold_sweep.py, scaffold_sweep.log, package_project.py, and project_execution_report.md
    for f in ["run_scaffold_sweep.py", "scaffold_sweep.log", "package_project.py", "project_execution_report.md"]:
        src_f = os.path.join(workspace_dir, f)
        if os.path.exists(src_f):
            shutil.copy2(src_f, os.path.join(ws_dest, f))
    
    # Copy dibeatic_retinopathy recursively
    dr1_src = os.path.join(workspace_dir, "dibeatic_retinopathy")
    dr1_dest = os.path.join(ws_dest, "dibeatic_retinopathy")
    print("  - Copying dibeatic_retinopathy (with datasets)...")
    shutil.copytree(dr1_src, dr1_dest, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
                
    # Copy dibetic_retinopathy2 recursively
    dr2_src = os.path.join(workspace_dir, "dibetic_retinopathy2")
    dr2_dest = os.path.join(ws_dest, "dibetic_retinopathy2")
    print("  - Copying dibetic_retinopathy2 (with datasets)...")
    shutil.copytree(dr2_src, dr2_dest, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))

    # 2. Copy Antigravity system directories
    print("[INFO] Copying Antigravity system brain and logs...")
    brain_src = os.path.join(app_data_dir, "brain", conv_id)
    brain_dest = os.path.join(sys_dest, "brain", conv_id)
    os.makedirs(brain_dest, exist_ok=True)
    if os.path.exists(brain_src):
        shutil.copytree(brain_src, brain_dest, dirs_exist_ok=True)
        
    knowledge_src = os.path.join(app_data_dir, "knowledge")
    knowledge_dest = os.path.join(sys_dest, "knowledge")
    os.makedirs(knowledge_dest, exist_ok=True)
    if os.path.exists(knowledge_src):
        shutil.copytree(knowledge_src, knowledge_dest, dirs_exist_ok=True)

    # 3. Create restoration script
    print("[INFO] Creating restore_project.py script...")
    restore_script_content = f"""# Automatically generated restore script for Antigravity Workspace Handoff
import os
import shutil
import sys

def restore():
    print("=== Antigravity Project Handoff Restoration ===")
    
    # Locate destination directories
    target_workspace = input("Enter target path for workspace directory [default: ~/Desktop/Antigravity /projects]: ").strip()
    if not target_workspace:
        target_workspace = os.path.expanduser("~/Desktop/Antigravity /projects")
        
    target_appdata = input("Enter target path for Antigravity App Data directory [default: ~/.gemini/antigravity-ide]: ").strip()
    if not target_appdata:
        target_appdata = os.path.expanduser("~/.gemini/antigravity-ide")
        
    print(f"\\nWorkspace Destination: {{target_workspace}}")
    print(f"App Data Destination:  {{target_appdata}}")
    confirm = input("Proceed with restoration? (y/n): ").strip().lower()
    if confirm != 'y':
        print("Restoration cancelled.")
        sys.exit(0)
        
    # Create target folders
    os.makedirs(target_workspace, exist_ok=True)
    os.makedirs(target_appdata, exist_ok=True)
    
    # 1. Restore Workspace files
    print("\\n[RESTORE] Restoring workspace files...")
    ws_src = os.path.join("workspace")
    if os.path.exists(ws_src):
        for item in os.listdir(ws_src):
            src_item = os.path.join(ws_src, item)
            dest_item = os.path.join(target_workspace, item)
            if os.path.exists(dest_item):
                print(f"  - Overwriting existing {{item}}...")
                if os.path.isdir(dest_item):
                    shutil.rmtree(dest_item)
                else:
                    os.remove(dest_item)
            if os.path.isdir(src_item):
                shutil.copytree(src_item, dest_item)
            else:
                shutil.copy2(src_item, dest_item)
        print("Workspace restoration complete.")
    else:
        print("[ERROR] 'workspace' directory not found in the bundle!")
        sys.exit(1)

    # 2. Restore App Data files (brain, logs, knowledge)
    print("\\n[RESTORE] Restoring Antigravity system directories...")
    sys_src = "antigravity_system"
    if os.path.exists(sys_src):
        # Restore brain
        brain_src_dir = os.path.join(sys_src, "brain")
        brain_dest_dir = os.path.join(target_appdata, "brain")
        os.makedirs(brain_dest_dir, exist_ok=True)
        if os.path.exists(brain_src_dir):
            shutil.copytree(brain_src_dir, brain_dest_dir, dirs_exist_ok=True)
            
        # Restore knowledge
        knowledge_src_dir = os.path.join(sys_src, "knowledge")
        knowledge_dest_dir = os.path.join(target_appdata, "knowledge")
        os.makedirs(knowledge_dest_dir, exist_ok=True)
        if os.path.exists(knowledge_src_dir):
            shutil.copytree(knowledge_src_dir, knowledge_dest_dir, dirs_exist_ok=True)
            
        print("System directories restoration complete.")
    else:
        print("[ERROR] 'antigravity_system' directory not found in the bundle!")
        sys.exit(1)
        
    print("\\n=== Restoration successfully finished! ===")
    print("You can now open the workspace in Antigravity on this machine and continue instantly.")

if __name__ == '__main__':
    restore()
"""
    
    restore_file = os.path.join(bundle_dir, "restore_project.py")
    with open(restore_file, "w") as f:
        f.write(restore_script_content)
        
    # 4. Create README in bundle
    print("[INFO] Creating README in bundle...")
    readme_content = f"""# Antigravity Workspace Export Bundle
This bundle contains all code, datasets, notebooks, checkpoints, logs, and brain state for the Federated Learning Diabetic Retinopathy research.

## Bundle Contents:
1. `workspace/`: All code, sweep scripts, IPython notebooks, result CSVs, plots, AND raw datasets (IDRiD and APTOS 2019).
2. `antigravity_system/`: The Antigravity conversation database, chat logs (`transcript.jsonl` for conversation `c58359b8-4e4a-41ca-9320-d49a6dcf0d81`), and knowledge base rules.
3. `restore_project.py`: Python script to restore all workspace files and Antigravity system directories to their correct paths on a new machine.

## How to restore this project on another PC:
1. Copy this bundle to your other PC.
2. Open a terminal in the folder containing `restore_project.py`.
3. Run the restore script:
   ```bash
   python3 restore_project.py
   ```
4. Follow the prompts (press enter to select the default paths).
5. Fire up Antigravity, and it will recognize the active session, state, and repository configurations instantly!
"""
    
    with open(os.path.join(bundle_dir, "README.md"), "w") as f:
        f.write(readme_content)
        
    # 5. Archive bundle to tar (uncompressed to save time on large datasets)
    print("[INFO] Archiving bundle into antigravity_project_bundle.tar...")
    archive_path = os.path.join(workspace_dir, "antigravity_project_bundle.tar")
    with tarfile.open(archive_path, "w") as tar:
        tar.add(bundle_dir, arcname=os.path.basename(bundle_dir))
        
    print(f"[SUCCESS] Packaged everything into {{archive_path}}!")
    print(f"You can now copy `antigravity_project_bundle.tar` directly to another PC.")

if __name__ == "__main__":
    package_project()

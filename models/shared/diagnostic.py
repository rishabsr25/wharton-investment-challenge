import json

# Load and inspect the JSON file
with open('portfolio_config.json', 'r', encoding='utf-8') as f:
    config = json.load(f)

print("=" * 80)
print("JSON DIAGNOSTIC REPORT")
print("=" * 80)

# Check views section
print("\n1. VIEWS SECTION:")
print(f"   'views' key exists: {'views' in config}")

if 'views' in config:
    views = config['views']
    print(f"   'enabled' key exists: {'enabled' in views}")
    
    if 'enabled' in views:
        enabled_value = views['enabled']
        print(f"   enabled value: {enabled_value}")
        print(f"   enabled type: {type(enabled_value)}")
        print(f"   enabled == True: {enabled_value == True}")
        print(f"   enabled is True: {enabled_value is True}")
        print(f"   bool(enabled): {bool(enabled_value)}")
    
    print(f"   'view_list' key exists: {'view_list' in views}")
    if 'view_list' in views:
        print(f"   Number of views: {len(views['view_list'])}")

# Print raw views section
print("\n2. RAW VIEWS SECTION:")
print(json.dumps(config.get('views', {}), indent=2))

# Check for encoding issues
print("\n3. CHECKING FOR HIDDEN CHARACTERS:")
with open('portfolio_config.json', 'r', encoding='utf-8') as f:
    content = f.read()
    
# Find the "enabled" line
import re
matches = re.findall(r'"enabled".*', content)
if matches:
    print(f"   Found 'enabled' line(s):")
    for match in matches:
        print(f"   → {repr(match)}")  # repr shows hidden characters

print("\n4. TEST: What does .get('enabled', False) return?")
print(f"   Result: {config.get('views', {}).get('enabled', False)}")
print(f"   Type: {type(config.get('views', {}).get('enabled', False))}")

print("\n" + "=" * 80)
print("RECOMMENDATION:")
print("=" * 80)

if config.get('views', {}).get('enabled', False):
    print("✓ Views are ENABLED - the issue is elsewhere in the code")
else:
    print("✗ Views are DISABLED in the JSON file")
    print("\nTry this fix:")
    print("1. Open portfolio_config.json")
    print('2. Find the line:    "enabled": true,')
    print('3. Delete it and type:    "enabled": true,')
    print("4. Make sure it uses straight quotes (\"), not curly quotes ("")")
    print("5. Save the file")
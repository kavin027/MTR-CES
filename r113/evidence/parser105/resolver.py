"""Post-process an unresolved label from a native decoder; never replace valid labels."""
import re
def normalize(label):
    return re.sub(r'[^\w\s-]', '', label).strip().lower() if isinstance(label,str) else ''
def resolve(token, candidates):
    """candidates: iterable of (displayed string, original label). No targets or votes."""
    key=normalize(token)
    ids={label for display,label in candidates if key and normalize(display)==key}
    if len(ids)==1:
        return next(iter(ids)),'recovered'
    return '__invalid__','ambiguous' if ids else 'unresolved'


"""Flat shim: ``wiki_form`` moved to ``rhizoma.context.wiki_form`` (T2/S2, slice 4).

Re-exports the whole module so every existing ``import wiki_form`` /
``from wiki_form import ...`` keeps working, unchanged.
"""

from rhizoma.context import wiki_form as _wiki_form_impl

# Reproduce the old flat module's entire namespace -- the public names and the
# private ones other modules reach across the boundary (some public names are
# bound outside ``__all__``, and private helpers are imported by other
# modules) -- so no name is silently dropped. Dunder attributes stay the
# shim's own.
for _name in dir(_wiki_form_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_wiki_form_impl, _name)

__all__ = list(_wiki_form_impl.__all__)
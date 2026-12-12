def classFactory(iface):
    from .plugin import EnkiPlugin
    return EnkiPlugin(iface)
